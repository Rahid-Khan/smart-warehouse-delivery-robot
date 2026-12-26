# API Reference

Base: `http://localhost:8000`. Interactive docs at `/docs` (OpenAPI).
Model selection is by registry id only; no filesystem paths are accepted.

## REST

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Service status, model/session/job counts |
| `GET /api/models` | Model registry with measured metrics |
| `GET /api/models/{model_id}` | One model + metadata (parameters, checkpoint) |
| `POST /api/simulation/create` | New session {model_id, warehouse, layout_seed, size, n_shelves, safety, seed, pickup, drop, robot, battery} |
| `POST /api/simulation/{id}/reset` | Reset with optional seed / pickup / drop / robot / battery / carrying (validated; 422 on invalid cells) |
| `POST /api/simulation/{id}/step` | One agent step; returns full snapshot |
| `POST /api/simulation/{id}/play?speed=4` | Stream steps over WebSocket |
| `POST /api/simulation/{id}/pause` | Pause streaming |
| `POST /api/simulation/{id}/stop` | Stop and reset session |
| `POST /api/training/start` | Start job {seed, episodes, domain_randomization, resume_from} (409 if one is running) |
| `POST /api/training/{run_id}/pause\|resume\|cancel` | Job control |
| `GET /api/training/{run_id}` | Progress + recent history |
| `GET /api/experiments` | Experiment registry |
| `GET /api/experiments/{run_id}` | One experiment |
| `GET /api/experiments/export.json` / `.csv` | Registry export |
| `POST /api/evaluation/start` | Evaluate {model_id, suite: original\|validation\|test} |
| `GET /api/evaluation/{evaluation_id}` | Evaluation status/result |
| `GET /api/analytics/summary` | Historical + advanced results + models |
| `GET /api/path-planning/compare?layout_seed=&seed=` | BFS/A*/agents on identical task |

Snapshot fields include grid, shelves, robot/pickup/drop/charger, battery,
carrying, steps, collisions, reward, event, Q-values for all 4 actions,
BFS planned path, executed path, and safety/battery-feasibility status.

## WebSocket

`WS /api/simulation/{id}/ws` — JSON events:
`simulation.started`, `simulation.step`, `simulation.pickup`,
`simulation.delivery`, `simulation.collision`, `simulation.charging`,
`simulation.failed`. Each carries the full snapshot as `data`.
