"""Local Llama 3 agent for LLM planning.

Runs Llama 3 8B locally on the GB10 using llama-cpp-python
with 4-bit quantization (~5GB VRAM).
"""

from __future__ import annotations

import logging
import time
from .base_agent import BaseLLMAgent

logger = logging.getLogger(__name__)


class LlamaAgent(BaseLLMAgent):
    """LLM planning agent powered by local Llama 3 8B.

    Uses llama-cpp-python for efficient 4-bit quantized inference
    on the GB10's GPU alongside the world model.
    """

    def __init__(
        self,
        model_path: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        quantization: str = "4bit",
        max_tokens: int = 2048,
        temperature: float = 0.7,
        action_dim: int = 7,
        plan_horizon: int = 5,
        num_candidates: int = 10,
        n_gpu_layers: int = -1,  # -1 = all layers on GPU
        n_ctx: int = 4096,
    ):
        super().__init__(
            action_dim=action_dim,
            plan_horizon=plan_horizon,
            num_candidates=num_candidates,
            temperature=temperature,
        )
        self.model_path = model_path
        self.max_tokens = max_tokens
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self._model = None
        self._total_tokens = 0
        self._total_time = 0.0

    @property
    def model(self):
        if self._model is None:
            self._load_model()
        return self._model

    def _load_model(self):
        """Load Llama model with quantization."""
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError(
                "llama-cpp-python not installed. Install with: "
                "pip install llama-cpp-python"
            )

        logger.info(f"Loading Llama model from {self.model_path}...")
        start = time.time()

        self._model = Llama.from_pretrained(
            repo_id=self.model_path,
            filename="*Q4_K_M.gguf",  # 4-bit quantized
            n_gpu_layers=self.n_gpu_layers,
            n_ctx=self.n_ctx,
            verbose=False,
        )

        elapsed = time.time() - start
        logger.info(f"Llama model loaded in {elapsed:.1f}s")

    def _call_llm(self, prompt: str, system: str = "") -> str:
        """Call local Llama model."""
        start = time.time()

        try:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            response = self.model.create_chat_completion(
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )

            text = response["choices"][0]["message"]["content"]

            # Track usage
            usage = response.get("usage", {})
            self._total_tokens += usage.get("total_tokens", 0)
            self._total_time += time.time() - start

            return text

        except Exception as e:
            logger.error(f"Llama inference error: {e}")
            return ""

    @property
    def inference_stats(self) -> dict:
        return {
            "total_tokens": self._total_tokens,
            "total_time_s": self._total_time,
            "tokens_per_second": (
                self._total_tokens / self._total_time
                if self._total_time > 0 else 0
            ),
            "cost_usd": 0.0,  # Free — local inference
        }
