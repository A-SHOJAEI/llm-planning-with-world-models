"""Run LLM planning experiments.

Usage:
    python -m scripts.plan --agent claude --task Lift [OPTIONS]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from common.data_utils import seed_everything
from configs.default import LLMPlanConfig

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM planning with world model")
    parser.add_argument("--agent", type=str, default="claude", choices=["claude", "llama", "random"])
    parser.add_argument("--task", type=str, default=None, help="Task/env name")
    parser.add_argument("--suite", type=str, default=None, help="Environment suite")
    parser.add_argument("--checkpoint", type=str, default=None, help="World model checkpoint")
    parser.add_argument("--episodes", type=int, default=None, help="Number of episodes")
    parser.add_argument("--candidates", type=int, default=None, help="Number of plan candidates")
    parser.add_argument("--horizon", type=int, default=None, help="Planning horizon")
    parser.add_argument("--replan-every", type=int, default=None, help="Replan every N steps (default=horizon)")
    parser.add_argument("--max-steps", type=int, default=None, help="Max steps per episode")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--save-dir", type=str, default=None)
    return parser.parse_args()


def create_agent(agent_type: str, config: LLMPlanConfig):
    """Create the LLM agent."""
    if agent_type == "claude":
        from agents.claude_agent import ClaudeAgent
        return ClaudeAgent(
            model=config.claude_model,
            max_tokens=config.claude_max_tokens,
            temperature=config.claude_temperature,
            action_dim=config.action_dim,
            plan_horizon=config.plan_horizon,
            num_candidates=config.num_candidates,
        )
    elif agent_type == "llama":
        from agents.llama_agent import LlamaAgent
        return LlamaAgent(
            model_path=config.llama_model,
            max_tokens=config.llama_max_tokens,
            temperature=config.llama_temperature,
            action_dim=config.action_dim,
            plan_horizon=config.plan_horizon,
            num_candidates=config.num_candidates,
        )
    elif agent_type == "random":
        # Random baseline agent for comparison
        from agents.base_agent import BaseLLMAgent
        class RandomAgent(BaseLLMAgent):
            def _call_llm(self, prompt, system=""):
                return ""
        return RandomAgent(
            action_dim=config.action_dim,
            plan_horizon=config.plan_horizon,
            num_candidates=config.num_candidates,
        )
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args()
    config = LLMPlanConfig()

    if args.task is not None:
        config.env_name = args.task
    if args.suite is not None:
        config.env_suite = args.suite
    if args.checkpoint is not None:
        config.world_model_checkpoint = args.checkpoint
    if args.episodes is not None:
        config.num_eval_episodes = args.episodes
    if args.candidates is not None:
        config.num_candidates = args.candidates
    if args.horizon is not None:
        config.plan_horizon = args.horizon
    if args.seed is not None:
        config.seed = args.seed

    seed_everything(config.seed)
    device = args.device

    # Create environment
    from dreamer_core.envs.wrappers import ImageEnvWrapper
    env = ImageEnvWrapper(
        env_name=config.env_name,
        env_suite=config.env_suite,
        image_size=config.image_size,
        seed=config.seed,
    )

    # Use actual env action dim (may differ from config default)
    actual_action_dim = env.action_dim
    logger.info(f"Environment action dim: {actual_action_dim}")

    # Load world model simulator
    from models.world_sim import WorldModelSimulator
    logger.info(f"Loading world model from {config.world_model_checkpoint}")
    world_sim = WorldModelSimulator.from_checkpoint(
        config.world_model_checkpoint,
        device=device,
        action_dim=actual_action_dim,
        image_size=config.image_size,
        in_channels=config.channels,
        embed_dim=config.embed_dim,
        deter_dim=config.deter_dim,
        stoch_dim=config.stoch_dim,
        stoch_classes=config.stoch_classes,
        hidden_dim=config.hidden_dim,
        cnn_depth=config.cnn_depth,
    )

    # Create value head
    from models.value_head import TrajectoryValueHead
    state_dim = config.deter_dim + config.stoch_dim * config.stoch_classes
    value_head = TrajectoryValueHead(
        state_dim=state_dim,
        hidden_dim=config.value_hidden_dim,
        num_layers=config.value_num_layers,
    ).to(device)

    # Create LLM agent (use actual env action dim)
    config.action_dim = actual_action_dim
    agent = create_agent(args.agent, config)
    logger.info(f"Agent: {args.agent}")

    # Create planner
    replan_every = args.replan_every or config.plan_horizon
    max_steps = args.max_steps or config.max_episode_steps

    from models.planner import WorldModelPlanner, run_planning_episode
    planner = WorldModelPlanner(
        agent=agent,
        world_sim=world_sim,
        value_head=value_head,
        num_candidates=config.num_candidates,
        plan_horizon=config.plan_horizon,
        replan_every=replan_every,
        device=device,
    )

    # Run episodes
    all_results = []
    task_desc = f"Control the walker to walk forward smoothly ({config.env_name} task)"

    for ep in range(config.num_eval_episodes):
        logger.info(f"Episode {ep + 1}/{config.num_eval_episodes}")
        result = run_planning_episode(
            planner, env, task_desc, max_steps=max_steps, device=device,
        )
        all_results.append(result)
        logger.info(f"  Return: {result['return']:.2f} | Length: {result['length']}")

    # Aggregate results
    returns = [r["return"] for r in all_results]
    lengths = [r["length"] for r in all_results]
    successes = [r["success"] for r in all_results if r["success"] is not None]

    summary = {
        "agent": args.agent,
        "task": config.env_name,
        "num_episodes": config.num_eval_episodes,
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "length_mean": float(np.mean(lengths)),
        "planner_stats": all_results[-1]["planner_stats"] if all_results else {},
    }
    if successes:
        summary["success_rate"] = float(np.mean(successes))

    # Agent-specific stats
    if args.agent == "claude" and hasattr(agent, "token_usage"):
        summary["claude_usage"] = agent.token_usage
    elif args.agent == "llama" and hasattr(agent, "inference_stats"):
        summary["llama_stats"] = agent.inference_stats

    logger.info("\n=== Results ===")
    for k, v in summary.items():
        if isinstance(v, (int, float)):
            logger.info(f"  {k}: {v:.4f}")
        else:
            logger.info(f"  {k}: {v}")

    # Save
    save_dir = Path(args.save_dir or config.results_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    results_path = save_dir / f"{args.agent}_results.json"
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Results saved to {results_path}")

    env.close()


if __name__ == "__main__":
    main()
