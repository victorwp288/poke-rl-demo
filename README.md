## Poké‑AI: Reinforcement Learning for Pokémon Showdown

Train and deploy a Deep Q‑Network agent to battle on Pokémon Showdown. Includes an offline simulated trainer (parallel), online training against live opponents, robust checkpoint/resume, best‑of‑run checkpointing, early stopping, mixed precision for GPUs, a hyperparameter tuner with k‑fold repeats, and a live TUI.

### Highlights
- DQN and Double DQN agents (TensorFlow/Keras)
- Offline simulated battles with parallel workers and centralized learning
- Online training: random opponents, ladder play, and continuous learning
- Mixed precision (float16 compute, float32 heads) and GPU memory‑growth
- Robust checkpoints (per‑frequency + `checkpoint_latest.h5`) and resume
- Best‑of‑run checkpointing during offline training (saves when eval improves)
- Early stopping on win‑rate improvement with patience (optional)
- Hyperparameter tuner with k‑fold style repeats and optional live TUI
- Battle logs, metrics JSON, and Weights & Biases integration

---

## Table of Contents
- Getting Started
- Configuration
- Usage (modes)
- Training Details (offline/online)
- Performance Tips (GPU/parallel/mixed precision)
- Checkpoints & Resume
- Logging & Monitoring
- Hyperparameter Tuning
- Project Structure
- Troubleshooting
- Contributing, License, Citation

---

## Getting Started

Prereqs: Python 3.8+, macOS/Linux. GPU optional but recommended for large runs.

```bash
# Clone
git clone <your-repo-url>
cd poke-ai

# Create venv and install deps
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# (Optional) Set credentials as env vars for online modes
export POKEMON_USERNAME="mybot"
export POKEMON_PASSWORD="********"
```

Quick offline smoke test (no internet):
```bash
python main.py --mode train --offline-only --config configs/default_config.yaml
```

---

## Configuration

Central config file: `configs/default_config.yaml`. You can override via CLI flags or environment variables. Key sections:

```yaml
pokemon_showdown:
  username: "CHANGE_ME"
  password: "CHANGE_ME"
  team: null
  battle_format: "gen9randombattle"

agent:
  type: "DQN"            # or "DoubleDQN"
  state_size: 150
  action_size: 9
  learning_rate: 0.001
  gamma: 0.95
  epsilon: 1.0
  epsilon_min: 0.01
  epsilon_decay: 0.995
  memory_size: 10000
  batch_size: 64
  target_update_freq: 1000

training:
  random_battles: 2000
  ladder_battles: 1000
  eval_frequency: 500
  gradient_steps: 2
  warmup_battles: 5
  max_steps_per_battle: 100
  checkpoint_frequency: 1000
  early_stopping: true
  patience: 1000
  min_win_rate_improvement: 0.01

performance:
  use_gpu: true
  gpu_memory_growth: true
  mixed_precision: true
  parallel_environments: 6
  parallel_infer_batch_size: 192

logging:
  level: INFO
  log_to_file: true
  track_metrics: true
  use_wandb: false

development:
  enable_tui: true
```

Environment variable overrides (examples):
```bash
export POKEMON_USERNAME="mybot"
export POKEMON_PASSWORD="..."
export POKEMON_TEAM="<exported-team-string>"
export POKEMON_FORMAT="gen8ou"
export USE_GPU=true
export WANDB_PROJECT=pokemon-rl
export WANDB_ENTITY=myuser
```

---

## Usage

The entrypoint supports five modes: `train | continue | battle | evaluate | tune`.

### Train
```bash
# Full pipeline (offline simulated phase + optional online training)
python main.py --mode train --config configs/default_config.yaml

# Offline only (no network needed)
python main.py --mode train --offline-only --config configs/default_config.yaml

# Quick test
python main.py --mode train --offline-only --random-battles 200 --config configs/default_config.yaml

# Enable GPU + WandB
python main.py --mode train --gpu --wandb --config configs/default_config.yaml
```

### Resume
```bash
# Continue from latest checkpoint (auto maintained)
python main.py --mode continue --config configs/default_config.yaml

# Or resume explicitly from a saved checkpoint
python main.py --mode train --load-model models/checkpoint_5000_random_training.h5
```

### Battle (online)
```bash
# Ladder session for 60 minutes
python main.py --mode battle --ladder-time 60

# Challenge a specific user
python main.py --mode battle --opponent "SomeUser"
```

### Evaluate (offline or online)
```bash
# Offline simulated evaluation (no internet)
python main.py --mode evaluate --offline-only --config configs/default_config.yaml --eval-battles 200

# Online evaluation against random or max_power opponents
python main.py --mode evaluate --config configs/default_config.yaml --eval-battles 100 --eval-opponent random
python main.py --mode evaluate --config configs/default_config.yaml --eval-battles 100 --eval-opponent max_power
```

### Tune
```bash
# Random search using config.tuning.parameter_space (saves results to logs/tuning)
python main.py --mode tune --config configs/default_config.yaml

# Override tuner at CLI
python main.py --mode tune --tune-method random --tune-trials 10 --tune-kfolds 3 --tune-time-min 30 --tune-metric win_rate --tune-tui
```

---

## Training Details

### Offline Simulated Training
- Parallel workers generate experience; the main thread serves batched inference and applies learning.
- Controlled by `performance.parallel_environments` and `performance.parallel_infer_batch_size`.
- Periodic offline eval sweeps (epsilon=0) can be enabled via `training.eval_sweep_every`.
- Best‑of‑run checkpoint: when an eval sweep improves, weights are saved to `models/best_of_run.weights.h5`.

### Online Training
- Phase 1: random opponents; Phase 2: ladder.
- Frequency‑based evaluation checkpoints via `training.eval_frequency`.
- Continuous learning and adaptive exploration are available in battle mode.

### Early Stopping
- Enabled by `training.early_stopping` with `patience` and `min_win_rate_improvement`.
- Applied to simulated training (single/parallel) and online loops. For long offline runs, consider turning it off and relying on best‑of‑run.

---

## Performance Tips

- Set `performance.mixed_precision: true` to enable float16 compute (the Q‑head remains float32 for numeric stability).
- Increase `agent.batch_size` (e.g., 128–256) and `performance.parallel_infer_batch_size` (e.g., 512–1024) on GPUs.
- Raise `performance.parallel_environments` (e.g., 8–16) to saturate compute.
- Increase `agent.memory_size` (e.g., 100k–500k) for sample diversity.
- Seeds are set from `tuning.seed` for Python/NumPy/TF.

---

## Checkpoints & Resume

- The trainer saves numbered checkpoints every `training.checkpoint_frequency` battles and also maintains `models/checkpoint_latest.h5`.
- Models are saved as Keras weights with companion params:
  - Weights: `*.weights.h5`
  - Params:  `*.weights_params.json`
- Loading accepts `.h5` and will auto‑map to the corresponding `*.weights.h5` if present.

---

## Logging & Monitoring

- Python logs: `logs/pokemon_rl_*.log`
- Metrics JSON: `logs/metrics_*.json` and `logs/training_log_*.json`
- Battle logs (online): `logs/battles_*.json`
- Optional live TUI for simulated training (`development.enable_tui: true`)
- Weights & Biases: enable with `--wandb` or `logging.use_wandb: true`

---

## Hyperparameter Tuning

- Define spaces under `tuning.parameter_space` (nested by section).
- Methods: `random` or `grid`, with `max_trials`, `k_folds`, and optional time budget.
- Results are saved to `logs/tuning/*` including `best_config.yaml` for direct training and resume:

```bash
# Train with best config
python main.py --mode train --offline-only --config logs/tuning/best_config.yaml

# Resume with TUI and best checkpoint; choose remaining battles
python main.py --mode train --offline-only --config logs/tuning/best_config.yaml \
  --load-model models/best_of_run.weights.h5 --random-battles 10000
```

---

## Project Structure

```
poke-ai/
├── src/
│   ├── dqn_agent.py          # DQN & Double DQN agents
│   ├── trainer.py            # Online training pipeline
│   ├── simulated_trainer.py  # Offline/parallel simulated training
│   ├── simulated_env.py      # Lightweight simulated battle environment
│   ├── pokemon_env.py        # poke-env wrapper and RL player
│   ├── battle_interface.py   # Battle sessions (ladder/challenges)
│   ├── tuner.py              # Hyperparameter tuning
│   ├── logger.py             # Metrics/logging (W&B optional)
│   ├── tui.py                # Minimal live terminal UI
│   └── config.py             # Config dataclasses + manager
├── configs/
│   └── default_config.yaml   # Default config
├── models/                   # Saved checkpoints/final weights
├── logs/                     # Metrics, logs, tuning outputs
├── data/                     # Optional datasets/exports
├── main.py                   # Entry point
└── README.md
```

---

## Troubleshooting

Connection (online modes)
- Set `POKEMON_USERNAME`/`POKEMON_PASSWORD`
- Confirm server `sim.smogon.com:8000` is reachable

GPU/TF issues
- Ensure proper TensorFlow build for your platform
- Keep `gpu_memory_growth: true` on multi‑tenant GPUs
- Disable mixed precision if encountering NaNs (rare)

Training stalls or poor learning
- Lower `learning_rate`; increase `target_update_freq`
- Increase replay buffer and batch size
- Verify reward shaping and state embedding

OOM or slow training
- Reduce batch size / number of workers
- Lower `parallel_infer_batch_size`

---

## Contributing

PRs are welcome. Please format with Black and lint with Flake8 before submitting.

```bash
black .
flake8 src tests
pytest -q
```

---

## License

MIT License. See `LICENSE`.

---

## Citation

```bibtex
@software{pokemon_rl_2025,
  title   = {Poké-AI: Reinforcement Learning for Pokémon Showdown},
  author  = {Your Name},
  year    = {2025},
  url     = {https://github.com/yourusername/poke-ai}
}
```