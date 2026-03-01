"""Default configuration for LLM Planning with World Model."""

from dataclasses import dataclass


@dataclass
class LLMPlanConfig:
    """Configuration for LLM-based planning with world model simulation."""

    # World model (from Project 1)
    world_model_checkpoint: str = "checkpoints/dreamer/dreamer_best.pt"
    deter_dim: int = 512
    stoch_dim: int = 32
    stoch_classes: int = 32
    hidden_dim: int = 512
    embed_dim: int = 1024
    cnn_depth: int = 48
    image_size: int = 64
    channels: int = 3
    action_dim: int = 7

    # Planning
    num_candidates: int = 10
    plan_horizon: int = 5  # Actions per plan
    replan_every: int = 1  # Replan after N executed actions
    max_episode_steps: int = 200

    # Value head
    value_hidden_dim: int = 256
    value_num_layers: int = 3

    # LLM agents
    claude_model: str = "claude-sonnet-4-20250514"
    claude_max_tokens: int = 2048
    claude_temperature: float = 0.7

    llama_model: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    llama_quantization: str = "4bit"
    llama_max_tokens: int = 2048
    llama_temperature: float = 0.7

    # Environment
    env_name: str = "Lift"
    env_suite: str = "robosuite"

    # Evaluation
    num_eval_episodes: int = 20
    seed: int = 42

    # Logging
    log_dir: str = "logs"
    results_dir: str = "results/llmplan"
