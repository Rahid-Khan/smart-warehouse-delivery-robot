# Training Pipeline

## Original assignment pipeline

`python train_all.py` — Q-learning, DQN and Double DQN (seeds 336/337/338,
3,000 episodes each, curriculum 6×6 → 8×8 → 10×10), ablations, stress test.
Writes `models/`, `results/results.json`, plots. ~27 minutes on CPU.

## Advanced pipeline

```
PYTHONPATH=.:backend KERAS_BACKEND=jax \
  .venv/bin/python experiments/train_advanced.py
```

Trains Dueling Double DQN + PER + 3-step returns with domain randomization
(same 3,000-episode budget, seed 336), then evaluates original vs advanced
on identical suites (original / validation / test / stress). Writes
`models/advanced_agent.weights.h5`, `results/advanced_results.json`, and an
experiment record in `results/experiments.db`.

## Configuration

`TrainConfig` (`backend/app/training/runner.py`) centralizes seed, episodes,
gamma, n-step, batch size, replay capacity, learning rate, epsilon schedule,
domain randomization, feature version, and checkpoint interval. The same
config object is stored with every experiment run.

## Resumable checkpoints

Each checkpoint directory contains online/target weights, `state.json`
(counters, epsilon, config, history, run id), and `replay.pkl`
(prioritized-replay contents). Resuming restores all of it; the API accepts
`resume_from` with a previous run id. Best-model files are never overwritten
without a validated replacement — advanced weights live beside, not over,
the original `best_model.keras`.

## Experiment tracking

SQLite (`results/experiments.db`): run id, agent, seed, config, metrics,
evaluation, artifact path, environment version, status, timestamps,
duration. Export via `GET /api/experiments/export.json|csv`.

## Job control

One training job at a time (API returns 409 otherwise). Jobs support
pause/resume/cancel, checkpoint on cancel, and surface failures in their
status instead of swallowing them. Training never starts on dashboard open.
