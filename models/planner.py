"""Planning loop orchestrator.

Coordinates the LLM agent and world model simulator:
  1. LLM proposes candidate action sequences
  2. World model simulates each candidate
  3. Value head scores predicted trajectories
  4. LLM re-ranks with feedback
  5. Execute best action, repeat
"""

from __future__ import annotations

import logging
import time
from typing import Dict, Optional

import numpy as np
import torch

from agents.base_agent import BaseLLMAgent, PlanEvaluation
from models.world_sim import WorldModelSimulator
from models.value_head import TrajectoryValueHead

logger = logging.getLogger(__name__)


class WorldModelPlanner:
    """LLM + World Model planning loop.

    The planner:
    1. Receives a task description and current observation
    2. Asks the LLM to propose N candidate action sequences
    3. Simulates each through the world model
    4. Scores trajectories with a value head
    5. Asks the LLM to select the best plan given simulation feedback
    6. Executes the first action of the selected plan
    7. Repeats
    """

    def __init__(
        self,
        agent: BaseLLMAgent,
        world_sim: WorldModelSimulator,
        value_head: Optional[TrajectoryValueHead] = None,
        num_candidates: int = 10,
        plan_horizon: int = 5,
        replan_every: int = 1,
        decode_frames: bool = False,
        device: str = "cpu",
    ):
        self.agent = agent
        self.world_sim = world_sim
        self.value_head = value_head
        self.num_candidates = num_candidates
        self.plan_horizon = plan_horizon
        self.replan_every = replan_every
        self.decode_frames = decode_frames
        self.device = device

        # Planning state
        self._current_plan: Optional[np.ndarray] = None
        self._plan_step: int = 0
        self._planning_stats = {
            "total_plans": 0,
            "total_simulations": 0,
            "total_planning_time": 0.0,
        }

    def plan_action(
        self,
        obs: torch.Tensor,
        task_description: str,
        scene_description: str = "",
        prev_action: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """Get the next action to execute.

        If a cached plan exists and hasn't expired, returns the next action
        from it. Otherwise, runs the full planning loop.

        Args:
            obs: (1, C, H, W) current observation.
            task_description: Natural language task goal.
            scene_description: Current scene description for LLM.
            prev_action: (1, action_dim) previous action.

        Returns:
            action: (action_dim,) action to execute.
        """
        # Check if we need to replan
        if self._current_plan is None or self._plan_step >= self.replan_every:
            self._current_plan = self._full_planning_loop(
                obs, task_description, scene_description, prev_action,
            )
            self._plan_step = 0

        # Get next action from plan
        action = self._current_plan[self._plan_step]
        self._plan_step += 1

        return action

    def _full_planning_loop(
        self,
        obs: torch.Tensor,
        task_description: str,
        scene_description: str,
        prev_action: Optional[torch.Tensor],
    ) -> np.ndarray:
        """Run the full LLM → simulate → evaluate → select loop.

        Returns:
            Selected action sequence: (H, action_dim).
        """
        start_time = time.time()

        # Step 1: Encode current observation
        state = self.world_sim.encode_observation(obs, prev_action)

        # Step 2: LLM proposes candidates
        candidates = self.agent.propose_actions(task_description, scene_description)
        logger.info(f"LLM proposed {len(candidates)} candidates")

        # Step 3: Simulate all candidates through world model
        action_seqs = torch.stack([
            torch.from_numpy(c.actions).float() for c in candidates
        ]).to(self.device)  # (N, H, action_dim)

        sim_result = self.world_sim.simulate(
            state, action_seqs, decode_frames=self.decode_frames,
        )
        self._planning_stats["total_simulations"] += len(candidates)

        # Step 4: Score with value head
        if self.value_head is not None and sim_result.latent_states is not None:
            with torch.no_grad():
                value_scores = self.value_head(sim_result.latent_states)
        else:
            value_scores = sim_result.total_returns

        # Step 5: Create evaluations
        evaluations = []
        for i, candidate in enumerate(candidates):
            evaluations.append(PlanEvaluation(
                candidate=candidate,
                predicted_return=sim_result.total_returns[i].item(),
                value_score=value_scores[i].item(),
            ))

        # Step 6: LLM re-ranks (only top-5 to save tokens)
        top_k = sorted(evaluations, key=lambda e: e.value_score, reverse=True)[:5]
        best_idx = self.agent.evaluate_plans(top_k)

        selected = top_k[best_idx]
        logger.info(
            f"Selected plan: '{selected.candidate.description}' "
            f"(return={selected.predicted_return:.3f}, value={selected.value_score:.3f})"
        )

        elapsed = time.time() - start_time
        self._planning_stats["total_plans"] += 1
        self._planning_stats["total_planning_time"] += elapsed
        logger.info(f"Planning took {elapsed:.2f}s")

        return selected.candidate.actions

    def reset(self):
        """Reset planner state for new episode."""
        self._current_plan = None
        self._plan_step = 0
        self.world_sim.reset()

    @property
    def stats(self) -> dict:
        stats = dict(self._planning_stats)
        if stats["total_plans"] > 0:
            stats["avg_planning_time"] = stats["total_planning_time"] / stats["total_plans"]
        return stats


def run_planning_episode(
    planner: WorldModelPlanner,
    env,
    task_description: str,
    max_steps: int = 200,
    device: str = "cpu",
) -> Dict:
    """Run a single planning episode.

    Args:
        planner: WorldModelPlanner instance.
        env: Environment with reset/step interface.
        task_description: Natural language goal.
        max_steps: Maximum episode length.
        device: Torch device.

    Returns:
        Episode metrics dict.
    """
    planner.reset()
    obs = env.reset()
    prev_action = None

    episode_return = 0.0
    episode_length = 0
    actions_taken = []

    for step in range(max_steps):
        obs_t = torch.from_numpy(obs).unsqueeze(0).float().to(device)

        if prev_action is not None:
            prev_action_t = torch.from_numpy(prev_action).unsqueeze(0).float().to(device)
        else:
            prev_action_t = None

        # Plan
        scene_desc = f"Step {step}/{max_steps}. Episode return so far: {episode_return:.2f}"
        action = planner.plan_action(
            obs_t, task_description, scene_desc, prev_action_t,
        )

        # Execute
        obs, reward, done, info = env.step(action)
        episode_return += reward
        episode_length += 1
        actions_taken.append(action.copy())
        prev_action = action

        if done:
            break

    return {
        "return": episode_return,
        "length": episode_length,
        "success": info.get("success", None) if isinstance(info, dict) else None,
        "planner_stats": planner.stats,
    }
