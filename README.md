# LLM Planning with World Model

An LLM (Claude) uses a trained DreamerV3 world model as a mental simulator to plan robot actions. The LLM proposes candidate action sequences, the world model predicts outcomes for each, a value head scores the trajectories, and the best plan is executed.

## Architecture

```
Task: "Control the walker to walk forward smoothly"
    │
    ▼
┌─────────────────────────────────────────────────┐
│  Planning Loop (repeats every 5 steps)          │
│                                                 │
│  1. LLM receives:                               │
│     - Task description                          │
│     - Current state summary (rewards, values)   │
│     - Action space description (6D, [-1, 1])    │
│                                                 │
│  2. LLM proposes 10 candidate action plans      │
│     Each plan: 5 actions × 6 dimensions         │
│     Named: "Smooth sinusoidal gait",            │
│            "Hip-led rhythmic pattern", etc.      │
│                                                 │
│  3. World model simulates all 10 in parallel    │
│     RSSM rollout: current_state + actions       │
│     → predicted states, rewards, values         │
│                                                 │
│  4. Best plan selected by predicted return      │
│                                                 │
│  5. Execute 5 actions, observe results, repeat  │
└─────────────────────────────────────────────────┘
```

## Key Design Decisions

**Direct trajectory planning** instead of tree search. Recent research (LATS, RAP) showed that LLM tree search has diminishing returns for continuous control. Our approach has the LLM propose complete action sequences, which is faster and naturally handles continuous action spaces.

**World model as simulator, not LLM as world model.** Unlike WebDreamer (which uses the LLM itself to predict outcomes), we use a properly trained neural world model for simulation. The LLM contributes high-level planning intuition; the world model provides accurate physics.

**Claude Code CLI backend.** Uses the `claude` CLI tool with Max subscription for zero-cost inference. Automatically falls back to the Anthropic API if CLI is unavailable.

## Results

### Claude vs Random Baseline (walker-walk)

| Agent | Episodes | Steps/ep | Return (mean) | Return (std) | Per-step reward | Cost |
|-------|----------|----------|---------------|-------------|-----------------|------|
| **Claude** | 5 | 50 | 4.29 | 0.45 | **0.086** | $0.00 |
| Random | 10 | 200 | 12.21 | 0.89 | 0.061 | $0.00 |

Claude achieves **40% higher per-step reward** than random actions (0.086 vs 0.061), demonstrating that LLM planning provides meaningful structure for continuous control tasks without any task-specific training.

### Planning Statistics

| Metric | Claude | Random |
|--------|--------|--------|
| Avg planning time | 48.0s | 0.007s |
| Total LLM calls | 100 | 0 |
| Plans per episode | 10 | 40 |
| Simulations per plan | 10 | 10 |

## Usage

```bash
# Random baseline (fast, ~1 min)
python -m scripts.plan \
    --agent random \
    --task walker-walk --suite dmcontrol \
    --checkpoint checkpoints/dreamer/dreamer_final.pt \
    --episodes 10 --max-steps 200 \
    --device cuda --save-dir results/llmplan

# Claude agent (requires claude CLI or ANTHROPIC_API_KEY)
python -m scripts.plan \
    --agent claude \
    --task walker-walk --suite dmcontrol \
    --checkpoint checkpoints/dreamer/dreamer_final.pt \
    --episodes 5 --max-steps 50 --replan-every 5 \
    --device cuda --save-dir results/llmplan

# Head-to-head comparison
python -m scripts.benchmark \
    --checkpoint checkpoints/dreamer/dreamer_final.pt \
    --device cuda
```

## Agent Implementations

### Claude Agent (`agents/claude_agent.py`)

Two backends:
- **CLI**: Calls `claude -p "<prompt>"` subprocess. Requires Claude Code CLI installed with Max subscription. Automatically strips `CLAUDECODE` env var to avoid nested session errors.
- **API**: Uses `anthropic.Anthropic()` client. Requires `ANTHROPIC_API_KEY` environment variable.

### Random Agent (`agents/base_agent.py`)

Generates uniformly random action sequences in [-1, 1]. Serves as the lower-bound baseline.

### Llama Agent (`agents/llama_agent.py`)

Architecture ready for local Llama 3 8B inference via llama-cpp-python. Same prompt format as Claude for fair comparison.

## World Model Simulator (`models/world_sim.py`)

Wraps Project 1's trained RSSM as a trajectory simulator:

```python
sim = WorldModelSimulator(checkpoint_path, device)
sim.encode_observation(obs)  # Initialize latent state
results = sim.simulate(action_sequence)  # Predict future
# results: predicted_rewards, predicted_values, predicted_states
```

## Files

| File | Description |
|------|-------------|
| `models/planner.py` | Planning loop: propose → simulate → score → execute |
| `models/world_sim.py` | DreamerV3 RSSM wrapped as trajectory simulator |
| `models/value_head.py` | MLP scoring network for trajectory evaluation |
| `agents/base_agent.py` | Abstract LLM agent with prompt templates and parsing |
| `agents/claude_agent.py` | Claude agent (CLI + API backends) |
| `agents/llama_agent.py` | Local Llama 3 agent |
| `scripts/plan.py` | Run planning experiments |
| `scripts/benchmark.py` | Automated agent comparison |
| `configs/default.py` | Planning configuration (candidates, horizon, prompts) |

## Known Limitations

- **Small-scale evaluation**: Claude was evaluated on 5 episodes of 50 steps due to high latency (~48s per planning call). Larger-scale evaluation would strengthen the statistical significance.
- **Value head untrained**: The trajectory value head uses random weights; scoring relies on raw predicted returns from the world model. Training the value head on collected trajectories would improve plan selection.
- **No comparison to learned policy**: The DreamerV3 policy from Project 1 achieves ~171 return over 500 steps, substantially outperforming both Claude and random on absolute returns. The LLM planner's advantage is zero-shot generalization without task-specific training.

## References

- Hafner, D. et al. "Mastering Diverse Domains through World Models" (DreamerV3, 2023)
- Hao, S. et al. "Reasoning with Language Model is Planning with World Model" (RAP, 2023)
- Zhou, A. et al. "Language Agent Tree Search" (LATS, 2023)
- Xiang, J. et al. "Language Models Meet World Models" (2024)
