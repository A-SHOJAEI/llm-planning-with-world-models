"""Claude agent for LLM planning.

Supports two backends:
  1. Claude Code CLI (default) — uses Max subscription, no API key needed
  2. Anthropic API — requires ANTHROPIC_API_KEY, pay-per-token

The CLI backend calls `claude -p "prompt"` via subprocess, which uses
your Claude Max subscription. This is free for Max subscribers.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from typing import Optional

from .base_agent import BaseLLMAgent

logger = logging.getLogger(__name__)


class ClaudeAgent(BaseLLMAgent):
    """LLM planning agent powered by Claude.

    By default uses the Claude Code CLI (included with Max subscription).
    Falls back to Anthropic API if CLI is unavailable and API key is set.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 2048,
        temperature: float = 0.7,
        action_dim: int = 7,
        plan_horizon: int = 5,
        num_candidates: int = 10,
        api_key: Optional[str] = None,
        backend: str = "auto",  # "cli", "api", or "auto"
    ):
        super().__init__(
            action_dim=action_dim,
            plan_horizon=plan_horizon,
            num_candidates=num_candidates,
            temperature=temperature,
        )
        self.model = model
        self.max_tokens = max_tokens
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._client = None
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_calls = 0

        # Determine backend
        if backend == "auto":
            if shutil.which("claude"):
                self._backend = "cli"
                logger.info("Using Claude Code CLI backend (Max subscription)")
            elif self._api_key:
                self._backend = "api"
                logger.info("Using Anthropic API backend")
            else:
                raise RuntimeError(
                    "No Claude backend available. Install Claude Code CLI "
                    "(Max subscription) or set ANTHROPIC_API_KEY."
                )
        else:
            self._backend = backend

    @property
    def client(self):
        if self._client is None:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self._api_key)
            except ImportError:
                raise ImportError(
                    "anthropic package not installed. Install with: pip install anthropic"
                )
        return self._client

    def _call_llm(self, prompt: str, system: str = "") -> str:
        """Call Claude via CLI or API."""
        if self._backend == "cli":
            return self._call_cli(prompt, system)
        else:
            return self._call_api(prompt, system)

    def _call_cli(self, prompt: str, system: str = "") -> str:
        """Call Claude via the Claude Code CLI (Max subscription)."""
        try:
            full_prompt = prompt
            if system:
                full_prompt = f"{system}\n\n{prompt}"

            # Remove CLAUDECODE env var to allow nested CLI calls
            env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}

            result = subprocess.run(
                ["claude", "-p", full_prompt, "--model", self.model],
                capture_output=True,
                text=True,
                timeout=300,
                env=env,
            )

            self._total_calls += 1

            if result.returncode != 0:
                logger.error(f"Claude CLI error (exit {result.returncode}): {result.stderr[:200]}")
                return ""

            return result.stdout.strip()

        except subprocess.TimeoutExpired:
            logger.error("Claude CLI timed out after 300s")
            return ""
        except Exception as e:
            logger.error(f"Claude CLI error: {e}")
            return ""

    def _call_api(self, prompt: str, system: str = "") -> str:
        """Call Claude via the Anthropic API."""
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )

            self._total_input_tokens += message.usage.input_tokens
            self._total_output_tokens += message.usage.output_tokens
            self._total_calls += 1

            return message.content[0].text

        except Exception as e:
            logger.error(f"Claude API error: {e}")
            return ""

    @property
    def total_cost_estimate(self) -> float:
        """Estimate total API cost in USD. CLI usage is free (Max subscription)."""
        if self._backend == "cli":
            return 0.0
        input_cost = self._total_input_tokens * 3.0 / 1_000_000
        output_cost = self._total_output_tokens * 15.0 / 1_000_000
        return input_cost + output_cost

    @property
    def token_usage(self) -> dict:
        return {
            "backend": self._backend,
            "total_calls": self._total_calls,
            "input_tokens": self._total_input_tokens,
            "output_tokens": self._total_output_tokens,
            "estimated_cost_usd": self.total_cost_estimate,
        }
