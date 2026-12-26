# Implementation Roadmap

Upgrade path from academic assignment to interactive platform, executed
phase by phase. Each phase ends with tests run, changed files reported, and
measured results where applicable. Original baselines and historical
benchmarks are preserved throughout; new results are reported separately.

| Phase | Work | Status |
|---|---|---|
| A | Repository audit + architecture/roadmap docs | Done |
| B | Correctness fixes: reset-option validation, feature-doc consistency, tests | Done |
| C | Advanced agent: Dueling Double DQN + Prioritized Replay + N-step returns, common agent interface | Done |
| D | Domain randomization (layouts, starts, battery, sizes) + unseen-layout evaluation vs original model on identical scenarios | Done |
| E | Training infrastructure: central config, resumable checkpoints, SQLite experiment tracking, JSON/CSV export | Done |
| F | FastAPI backend: simulation sessions, model registry, training jobs, evaluation, analytics, WebSocket events | Done |
| G | React + TypeScript frontend: operations dashboard + interactive warehouse simulator (Canvas) | Done |
| H | Analytics, BFS/A* path-planning comparison, guided demo scenarios | Done |
| I | Testing: pytest (env/agents/backend), frontend build, end-to-end smoke | Done |
| J | Portfolio: README, docs set, screenshots, presentation outline, ZIP + GitHub update | Done |

## Priorities (in order)

1. Agent intelligence — generalization first, algorithm upgrades second.
2. Backend architecture — sessions, jobs, WebSockets, resumable checkpoints.
3. Interactive simulator — the centerpiece screen.
4. Training + analytics — live metrics, comparison, exports.
5. Portfolio presentation — README, screenshots, docs, demo.

## Execution rules

- Work inside the existing repository; preserve the original assignment.
- Never remove Q-learning / DQN / Double DQN baselines or historical results.
- No hardcoded dashboard metrics, no fake training progress.
- No improvement claim without experimental evidence on identical scenarios.
- No secrets or arbitrary filesystem access exposed through the API.
- Smoke tests and controlled experiments before any expensive training.
- Backward compatibility with the saved 21-feature model.
