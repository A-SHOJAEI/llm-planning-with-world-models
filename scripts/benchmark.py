"""Claude vs Llama 3 benchmark comparison.

Runs both LLM agents on the same tasks with the same world model
and compares success rate, planning quality, speed, and cost.

Usage:
    python -m scripts.benchmark [OPTIONS]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from common.data_utils import seed_everything
from configs.default import LLMPlanConfig

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Claude vs Llama benchmark")
    parser.add_argument("--task", type=str, default="Lift")
    parser.add_argument("--suite", type=str, default="robosuite")
    parser.add_argument("--checkpoint", type=str, required=True, help="World model checkpoint")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--save-dir", type=str, default="results/llmplan/benchmark")
    return parser.parse_args()


def run_agent_benchmark(
    agent_type: str,
    config: LLMPlanConfig,
    env,
    world_sim,
    value_head,
    num_episodes: int,
    device: str,
) -> dict:
    """Run benchmark for a single agent type."""
    from scripts.plan import create_agent
    from models.planner import WorldModelPlanner, run_planning_episode

    agent = create_agent(agent_type, config)
    planner = WorldModelPlanner(
        agent=agent,
        world_sim=world_sim,
        value_head=value_head,
        num_candidates=config.num_candidates,
        plan_horizon=config.plan_horizon,
        device=device,
    )

    task_desc = f"Pick up the object using the robot arm ({config.env_name} task)"

    results = []
    start = time.time()

    for ep in range(num_episodes):
        logger.info(f"[{agent_type}] Episode {ep + 1}/{num_episodes}")
        result = run_planning_episode(
            planner, env, task_desc, max_steps=config.max_episode_steps, device=device,
        )
        results.append(result)

    total_time = time.time() - start

    returns = [r["return"] for r in results]
    lengths = [r["length"] for r in results]
    successes = [r["success"] for r in results if r["success"] is not None]

    summary = {
        "agent": agent_type,
        "num_episodes": num_episodes,
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "return_median": float(np.median(returns)),
        "length_mean": float(np.mean(lengths)),
        "total_time_s": total_time,
        "time_per_episode_s": total_time / max(num_episodes, 1),
    }

    if successes:
        summary["success_rate"] = float(np.mean(successes))
        summary["success_std"] = float(np.std(successes))

    if agent_type == "claude" and hasattr(agent, "token_usage"):
        summary["token_usage"] = agent.token_usage
    elif agent_type == "llama" and hasattr(agent, "inference_stats"):
        summary["inference_stats"] = agent.inference_stats

    summary["planner_stats"] = results[-1]["planner_stats"] if results else {}

    return summary


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args()
    config = LLMPlanConfig()
    config.env_name = args.task
    config.env_suite = args.suite
    config.world_model_checkpoint = args.checkpoint
    config.num_eval_episodes = args.episodes

    seed_everything(args.seed)

    # Create environment
    from dreamer_core.envs.wrappers import ImageEnvWrapper
    env = ImageEnvWrapper(
        env_name=config.env_name,
        env_suite=config.env_suite,
        image_size=config.image_size,
        seed=args.seed,
    )

    # Use actual env action dim
    config.action_dim = env.action_dim

    # Load world model
    from models.world_sim import WorldModelSimulator
    world_sim = WorldModelSimulator.from_checkpoint(
        config.world_model_checkpoint,
        device=args.device,
        action_dim=env.action_dim,
        image_size=config.image_size,
        in_channels=config.channels,
        embed_dim=config.embed_dim,
        deter_dim=config.deter_dim,
        stoch_dim=config.stoch_dim,
        stoch_classes=config.stoch_classes,
        hidden_dim=config.hidden_dim,
        cnn_depth=config.cnn_depth,
    )

    # Value head
    from models.value_head import TrajectoryValueHead
    state_dim = config.deter_dim + config.stoch_dim * config.stoch_classes
    value_head = TrajectoryValueHead(
        state_dim=state_dim,
        hidden_dim=config.value_hidden_dim,
        num_layers=config.value_num_layers,
    ).to(args.device)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Run all agents
    agents_to_test = ["claude", "llama", "random"]
    all_results = {}

    for agent_type in agents_to_test:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running benchmark: {agent_type}")
        logger.info(f"{'='*50}")

        try:
            result = run_agent_benchmark(
                agent_type, config, env, world_sim, value_head,
                args.episodes, args.device,
            )
            all_results[agent_type] = result

            # Save individual result
            with open(save_dir / f"{agent_type}_benchmark.json", "w") as f:
                json.dump(result, f, indent=2, default=str)

        except Exception as e:
            logger.error(f"Failed to run {agent_type}: {e}")
            all_results[agent_type] = {"error": str(e)}

    # Print comparison table
    logger.info("\n" + "=" * 70)
    logger.info("BENCHMARK COMPARISON")
    logger.info("=" * 70)
    logger.info(f"{'Agent':<12} {'Return':>10} {'Success':>10} {'Time/Ep':>10} {'Cost':>10}")
    logger.info("-" * 70)

    for agent_type, result in all_results.items():
        if "error" in result:
            logger.info(f"{agent_type:<12} {'ERROR':>10}")
            continue

        ret = f"{result['return_mean']:.2f}±{result['return_std']:.2f}"
        success = f"{result.get('success_rate', 'N/A')}"
        if isinstance(success, float):
            success = f"{success:.1%}"
        time_ep = f"{result.get('time_per_episode_s', 0):.1f}s"

        cost = "Free"
        if "token_usage" in result:
            cost = f"${result['token_usage']['estimated_cost_usd']:.3f}"

        logger.info(f"{agent_type:<12} {ret:>10} {success:>10} {time_ep:>10} {cost:>10}")

    # Save combined results
    with open(save_dir / "benchmark_comparison.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    logger.info(f"\nResults saved to {save_dir}")
    env.close()


if __name__ == "__main__":
    main()
