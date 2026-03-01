"""Tests for Project 3: LLM Planning with World Model.

Tests the planning components without requiring LLM API access
or environment installation. Uses tiny configs for fast CPU execution.
"""

import pytest
import torch
import numpy as np

from models.value_head import TrajectoryValueHead
from models.world_sim import WorldModelSimulator, SimulationResult
from agents.base_agent import BaseLLMAgent, PlanCandidate, PlanEvaluation
from models.planner import WorldModelPlanner

# Tiny config for fast tests
BATCH = 2
ACTION_DIM = 7
DETER_DIM = 64
STOCH_DIM = 4
STOCH_CLASSES = 4
HIDDEN_DIM = 64
EMBED_DIM = 128
CNN_DEPTH = 16
IMAGE_SIZE = 64
CHANNELS = 3
STATE_DIM = DETER_DIM + STOCH_DIM * STOCH_CLASSES
HORIZON = 5
NUM_CANDIDATES = 3


class TestTrajectoryValueHead:
    def test_output_shape(self):
        head = TrajectoryValueHead(
            state_dim=STATE_DIM,
            hidden_dim=32,
            num_layers=2,
        )
        features = torch.randn(NUM_CANDIDATES, HORIZON, STATE_DIM)
        values = head(features)
        assert values.shape == (NUM_CANDIDATES,)

    def test_different_trajectories_different_values(self):
        head = TrajectoryValueHead(
            state_dim=STATE_DIM,
            hidden_dim=32,
            num_layers=2,
        )
        f1 = torch.randn(1, HORIZON, STATE_DIM)
        f2 = torch.randn(1, HORIZON, STATE_DIM) * 5
        v1 = head(f1)
        v2 = head(f2)
        assert not torch.allclose(v1, v2, atol=1e-3)

    def test_loss_computation(self):
        head = TrajectoryValueHead(
            state_dim=STATE_DIM,
            hidden_dim=32,
            num_layers=2,
        )
        features = torch.randn(NUM_CANDIDATES, HORIZON, STATE_DIM)
        targets = torch.randn(NUM_CANDIDATES)
        loss = head.loss(features, targets)
        assert loss.dim() == 0
        assert loss.item() >= 0
        loss.backward()

    def test_masked_input(self):
        head = TrajectoryValueHead(
            state_dim=STATE_DIM,
            hidden_dim=32,
            num_layers=2,
        )
        features = torch.randn(NUM_CANDIDATES, HORIZON, STATE_DIM)
        mask = torch.ones(NUM_CANDIDATES, HORIZON, dtype=torch.bool)
        mask[:, -2:] = False  # Mask last 2 steps
        values = head(features, mask=mask)
        assert values.shape == (NUM_CANDIDATES,)


class TestWorldModelSimulator:
    def setup_method(self):
        self.sim = WorldModelSimulator(
            action_dim=ACTION_DIM,
            image_size=IMAGE_SIZE,
            in_channels=CHANNELS,
            embed_dim=EMBED_DIM,
            deter_dim=DETER_DIM,
            stoch_dim=STOCH_DIM,
            stoch_classes=STOCH_CLASSES,
            hidden_dim=HIDDEN_DIM,
            cnn_depth=CNN_DEPTH,
        )

    def test_encode_observation(self):
        obs = torch.randn(1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
        state = self.sim.encode_observation(obs)
        assert "deter" in state
        assert "stoch" in state
        assert state["deter"].shape == (1, DETER_DIM)

    def test_simulate(self):
        obs = torch.randn(1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
        state = self.sim.encode_observation(obs)

        actions = torch.randn(NUM_CANDIDATES, HORIZON, ACTION_DIM)
        result = self.sim.simulate(state, actions)

        assert isinstance(result, SimulationResult)
        assert result.predicted_rewards.shape == (NUM_CANDIDATES, HORIZON)
        assert result.predicted_continues.shape == (NUM_CANDIDATES, HORIZON)
        assert result.total_returns.shape == (NUM_CANDIDATES,)
        assert result.latent_states.shape == (NUM_CANDIDATES, HORIZON, STATE_DIM)

    def test_simulate_with_decode(self):
        obs = torch.randn(1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
        state = self.sim.encode_observation(obs)

        actions = torch.randn(NUM_CANDIDATES, HORIZON, ACTION_DIM)
        result = self.sim.simulate(state, actions, decode_frames=True)

        assert result.predicted_frames is not None
        assert result.predicted_frames.shape == (
            NUM_CANDIDATES, HORIZON, CHANNELS, IMAGE_SIZE, IMAGE_SIZE
        )

    def test_reset(self):
        obs = torch.randn(1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
        self.sim.encode_observation(obs)
        assert self.sim._current_state is not None
        self.sim.reset()
        assert self.sim._current_state is None

    def test_different_actions_different_returns(self):
        obs = torch.randn(1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
        state = self.sim.encode_observation(obs)

        a1 = torch.randn(1, HORIZON, ACTION_DIM)
        a2 = torch.randn(1, HORIZON, ACTION_DIM) * 3

        r1 = self.sim.simulate(state, a1)
        r2 = self.sim.simulate(state, a2)

        # Different actions should generally produce different returns
        # (not guaranteed but very likely with random weights)
        assert not torch.allclose(r1.total_returns, r2.total_returns, atol=1e-3)


class MockLLMAgent(BaseLLMAgent):
    """Mock agent for testing without API calls."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._call_count = 0

    def _call_llm(self, prompt: str, system: str = "") -> str:
        self._call_count += 1

        if "Propose" in prompt or "propose" in prompt:
            # Return mock proposals
            plans = []
            for i in range(self.num_candidates):
                actions = np.random.uniform(-0.5, 0.5, (self.plan_horizon, self.action_dim))
                actions_str = str(actions.tolist())
                plans.append(
                    f"PLAN {i+1}: Move arm to position {i}\n"
                    f"ACTIONS: {actions_str}\n"
                )
            return "\n".join(plans)
        else:
            # Return mock selection
            return "BEST_PLAN: 1\nREASONING: This plan has the highest predicted return."


class TestBaseLLMAgent:
    def test_propose_actions(self):
        agent = MockLLMAgent(
            action_dim=ACTION_DIM,
            plan_horizon=HORIZON,
            num_candidates=NUM_CANDIDATES,
        )
        candidates = agent.propose_actions("Pick up the cube", "Robot arm at home position")
        assert len(candidates) == NUM_CANDIDATES
        for c in candidates:
            assert isinstance(c, PlanCandidate)
            assert c.actions.shape == (HORIZON, ACTION_DIM)
            assert np.all(c.actions >= -1.0)
            assert np.all(c.actions <= 1.0)

    def test_evaluate_plans(self):
        agent = MockLLMAgent(
            action_dim=ACTION_DIM,
            plan_horizon=HORIZON,
            num_candidates=NUM_CANDIDATES,
        )
        evals = [
            PlanEvaluation(
                candidate=PlanCandidate(
                    actions=np.zeros((HORIZON, ACTION_DIM)),
                    description=f"Plan {i}",
                ),
                predicted_return=float(i),
                value_score=float(i),
            )
            for i in range(3)
        ]
        best = agent.evaluate_plans(evals)
        assert 0 <= best < 3

    def test_parse_selection_robustness(self):
        agent = MockLLMAgent(action_dim=ACTION_DIM, plan_horizon=HORIZON)
        # Out of range should be clamped
        assert agent._parse_selection("BEST_PLAN: 999", 5) == 4
        assert agent._parse_selection("BEST_PLAN: 0", 5) == 0
        # Missing should default to 0
        assert agent._parse_selection("I think plan A is best", 5) == 0


class TestWorldModelPlanner:
    def test_plan_action(self):
        sim = WorldModelSimulator(
            action_dim=ACTION_DIM,
            image_size=IMAGE_SIZE,
            in_channels=CHANNELS,
            embed_dim=EMBED_DIM,
            deter_dim=DETER_DIM,
            stoch_dim=STOCH_DIM,
            stoch_classes=STOCH_CLASSES,
            hidden_dim=HIDDEN_DIM,
            cnn_depth=CNN_DEPTH,
        )
        agent = MockLLMAgent(
            action_dim=ACTION_DIM,
            plan_horizon=HORIZON,
            num_candidates=NUM_CANDIDATES,
        )
        value_head = TrajectoryValueHead(
            state_dim=STATE_DIM,
            hidden_dim=32,
            num_layers=2,
        )

        planner = WorldModelPlanner(
            agent=agent,
            world_sim=sim,
            value_head=value_head,
            num_candidates=NUM_CANDIDATES,
            plan_horizon=HORIZON,
        )

        obs = torch.randn(1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
        action = planner.plan_action(obs, "Pick up the cube")

        assert action.shape == (ACTION_DIM,)
        assert planner.stats["total_plans"] == 1

    def test_reset(self):
        sim = WorldModelSimulator(
            action_dim=ACTION_DIM,
            image_size=IMAGE_SIZE,
            in_channels=CHANNELS,
            embed_dim=EMBED_DIM,
            deter_dim=DETER_DIM,
            stoch_dim=STOCH_DIM,
            stoch_classes=STOCH_CLASSES,
            hidden_dim=HIDDEN_DIM,
            cnn_depth=CNN_DEPTH,
        )
        agent = MockLLMAgent(
            action_dim=ACTION_DIM,
            plan_horizon=HORIZON,
            num_candidates=NUM_CANDIDATES,
        )

        planner = WorldModelPlanner(
            agent=agent,
            world_sim=sim,
            num_candidates=NUM_CANDIDATES,
            plan_horizon=HORIZON,
        )

        obs = torch.randn(1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
        planner.plan_action(obs, "Pick up the cube")
        planner.reset()
        assert planner._current_plan is None
