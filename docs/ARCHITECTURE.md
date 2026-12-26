# Architecture

The project has two layers. The **original assignment layer** is preserved
exactly as submitted; the **platform layer** builds on top of it without
changing its rules, agents, or benchmark results.

## Layer 1 — Original assignment (preserved)

```
warehouse_env.py   Gymnasium envs: SmallWarehouseEnv (6x6), LargeWarehouseEnv (10x10)
q_learning.py      Tabular Q-learning (small warehouse)
dqn.py             DQN / Double DQN, replay buffer, target network, curriculum
train_all.py       Stages 2-4 pipeline -> models/, results/
plots.py           Report figures
demo_live.py       Terminal live demo (saved model, movable pickup/drop)
make_demo_gif.py   Demo animation
tests/             Environment rule tests
models/ results/ report/ demo/   Saved artefacts and historical benchmarks
```

## Layer 2 — Warehouse Intelligence Platform (upgrade)

```
backend/
  app/
    main.py            FastAPI application factory, CORS, routers
    core/config.py     Settings (paths, limits) from environment
    schemas/           Pydantic request/response models
    services/          Simulation sessions, model registry, training jobs
    rl/                Agent interface, advanced agent, domain randomization,
                       scenario suites, planners (BFS/A*), safety layer
    experiments/       SQLite experiment tracking + JSON/CSV export
    training/          Config, resumable checkpoints, training runner
  tests/               pytest: agents, env validation, API, jobs
  requirements.txt
frontend/
  src/
    App.tsx            Shell + page navigation
    pages/             Overview, Simulator, Agents, Training, PathPlanning,
                       Analytics, Models, Docs
    components/        Warehouse canvas, charts, metric cards, controls
    api.ts             Typed REST + WebSocket client
```

## Data flow

```
React dashboard  --REST-->  FastAPI  -->  simulation session (Gymnasium env)
                 <-WebSocket-  events     agent (Keras model / advanced agent)
                                          experiment store (SQLite)
```

Rules that keep the platform honest:

- Simulation rules live only in the Python environment; the frontend renders
  backend state and never moves the robot on its own.
- Dashboard metrics come from `results/results.json`, the experiment store,
  or live sessions — never hardcoded.
- Classical planners (BFS/A*) are reference comparisons, never reported as
  RL performance.
- Training never starts automatically when the dashboard opens; jobs are
  explicit, cancellable, and resource-limited (one at a time).

## State representation (versioned)

- **v1 enhanced (21 features)** — used by the saved assignment model:
  8 scaled base values + 5 target/charger displacement-and-distance +
  4 obstacle flags + 4 per-action distance-change features.
- The advanced agent keeps v1 for compatibility; any future feature change
  requires an ablation experiment before adoption.
