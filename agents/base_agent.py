"""Abstract base agent for LLM planning.

Both Claude and Llama agents implement this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class PlanCandidate:
    """A proposed action sequence with optional metadata."""
    actions: np.ndarray       # (H, action_dim) action sequence
    description: str = ""     # Natural language description of the plan
    confidence: float = 0.0   # LLM's self-assessed confidence [0, 1]


@dataclass
class PlanEvaluation:
    """Evaluation of a plan candidate after world model simulation."""
    candidate: PlanCandidate
    predicted_return: float
    value_score: float
    llm_score: float = 0.0   # LLM's ranking score after seeing predictions
    combined_score: float = 0.0


SYSTEM_PROMPT = """You are a robot controller planner. You control a robot with {action_dim} continuous action dimensions.

Each action is a vector of {action_dim} float values in [-1, 1], representing joint/motor velocity commands.

Your task: Given the current scene description and goal, propose action sequences that achieve the goal.

Rules:
- Each plan is a sequence of {horizon} action vectors
- Actions should be smooth (avoid extreme jumps between steps)
- Values should generally be moderate (between -0.5 and 0.5) for stable control
"""

PROPOSE_PROMPT = """Current task: {task_description}
Current scene: {scene_description}

Propose {num_candidates} different action sequences to achieve the goal.
Each sequence has {horizon} steps, each step has {action_dim} float values in [-1, 1].

Format each plan EXACTLY as:
PLAN 1: brief description
ACTIONS: [[0.1, -0.2, ...], [0.3, 0.0, ...], ...]

PLAN 2: brief description
ACTIONS: [[...], [...], ...]

Each ACTIONS array must contain exactly {horizon} sub-arrays of {action_dim} floats.
"""

EVALUATE_PROMPT = """You previously proposed {num_candidates} action plans. The world model simulated each one:

{simulation_results}

Based on the predicted outcomes (rewards and visual predictions), rank the plans from best to worst.
Select the single best plan to execute.

Respond with:
BEST_PLAN: [plan number, 1-indexed]
REASONING: [why this plan is best]
"""


class BaseLLMAgent(ABC):
    """Abstract base class for LLM planning agents."""

    def __init__(
        self,
        action_dim: int = 7,
        plan_horizon: int = 5,
        num_candidates: int = 10,
        temperature: float = 0.7,
    ):
        self.action_dim = action_dim
        self.plan_horizon = plan_horizon
        self.num_candidates = num_candidates
        self.temperature = temperature

    @abstractmethod
    def _call_llm(self, prompt: str, system: str = "") -> str:
        """Call the underlying LLM and return raw text response."""
        ...

    def propose_actions(
        self,
        task_description: str,
        scene_description: str,
    ) -> List[PlanCandidate]:
        """Ask LLM to propose candidate action sequences.

        Args:
            task_description: Natural language task goal.
            scene_description: Description of current scene state.

        Returns:
            List of PlanCandidate with proposed action sequences.
        """
        system = SYSTEM_PROMPT.format(
            action_dim=self.action_dim,
            horizon=self.plan_horizon,
        )
        prompt = PROPOSE_PROMPT.format(
            task_description=task_description,
            scene_description=scene_description,
            num_candidates=self.num_candidates,
            horizon=self.plan_horizon,
            action_dim=self.action_dim,
        )

        response = self._call_llm(prompt, system)
        return self._parse_proposals(response)

    def evaluate_plans(
        self,
        candidates: List[PlanEvaluation],
    ) -> int:
        """Ask LLM to select the best plan after seeing simulation results.

        Args:
            candidates: Evaluated plan candidates with simulation results.

        Returns:
            Index of the best plan (0-indexed).
        """
        # Format simulation results
        results_text = ""
        for i, eval_ in enumerate(candidates):
            results_text += (
                f"PLAN {i + 1}: {eval_.candidate.description}\n"
                f"  Predicted return: {eval_.predicted_return:.3f}\n"
                f"  Value score: {eval_.value_score:.3f}\n\n"
            )

        system = SYSTEM_PROMPT.format(
            action_dim=self.action_dim,
            horizon=self.plan_horizon,
        )
        prompt = EVALUATE_PROMPT.format(
            num_candidates=len(candidates),
            simulation_results=results_text,
        )

        response = self._call_llm(prompt, system)
        return self._parse_selection(response, len(candidates))

    def _parse_proposals(self, response: str) -> List[PlanCandidate]:
        """Parse LLM response into PlanCandidate objects."""
        import json
        import re

        candidates = []

        # Split by "PLAN N:" pattern
        plan_blocks = re.split(r'PLAN\s+\d+:', response)

        for block in plan_blocks[1:]:  # Skip text before first PLAN
            # Extract description
            lines = block.strip().split('\n')
            description = lines[0].strip() if lines else ""

            # Extract actions JSON — match outermost brackets
            actions_match = re.search(r'ACTIONS:\s*(\[[\s\S]*?\]\s*\])', block)
            if actions_match:
                try:
                    actions_str = actions_match.group(1)
                    # Clean up common LLM formatting issues
                    actions_str = actions_str.replace("'", '"')
                    # Remove trailing commas before ]
                    actions_str = re.sub(r',\s*\]', ']', actions_str)
                    actions = json.loads(actions_str)
                    actions = np.array(actions, dtype=np.float32)

                    # Validate shape
                    if actions.shape == (self.plan_horizon, self.action_dim):
                        actions = np.clip(actions, -1.0, 1.0)
                        candidates.append(PlanCandidate(
                            actions=actions,
                            description=description,
                        ))
                    elif actions.ndim == 2 and actions.shape[1] == self.action_dim:
                        # Truncate or pad to match horizon
                        if len(actions) > self.plan_horizon:
                            actions = actions[:self.plan_horizon]
                        elif len(actions) < self.plan_horizon:
                            pad = np.zeros((self.plan_horizon - len(actions), self.action_dim), dtype=np.float32)
                            actions = np.concatenate([actions, pad])
                        actions = np.clip(actions, -1.0, 1.0)
                        candidates.append(PlanCandidate(
                            actions=actions,
                            description=description,
                        ))
                except (json.JSONDecodeError, ValueError):
                    pass

        # If parsing failed, generate random candidates as fallback
        while len(candidates) < self.num_candidates:
            candidates.append(PlanCandidate(
                actions=np.random.uniform(-0.5, 0.5, (self.plan_horizon, self.action_dim)).astype(np.float32),
                description=f"Random fallback plan {len(candidates) + 1}",
            ))

        return candidates[:self.num_candidates]

    def _parse_selection(self, response: str, num_candidates: int) -> int:
        """Parse LLM's plan selection response."""
        import re
        match = re.search(r'BEST_PLAN:\s*(\d+)', response)
        if match:
            idx = int(match.group(1)) - 1  # Convert 1-indexed to 0-indexed
            return max(0, min(idx, num_candidates - 1))
        return 0  # Default to first plan
