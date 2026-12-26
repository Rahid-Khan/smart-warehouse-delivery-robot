# Engineering Audit

Audit of the original CSC-342(L) assignment implementation before the
platform upgrade. The original implementation and its benchmark results are
preserved unchanged; everything added by the upgrade is reported separately.

## What exists and works

| Component | State |
|---|---|
| `warehouse_env.py` | Custom Gymnasium envs (6×6 small, 10×10 large), seed-336 layouts, BFS connectivity guarantee, battery/charger, `check_env` passes, rgb_array + human rendering |
| `q_learning.py` | Tabular Q-learning from scratch, 100% greedy success (small) |
| `dqn.py` | DQN + Double DQN, replay buffer, target network, curriculum 6×6→8×8→10×10, 21-feature enhanced state |
| `train_all.py` | Full pipeline, per-run checkpoint models, results JSON/CSV, plots |
| `demo_live.py`, `make_demo_gif.py` | Live demo incl. moved pickup/drop; GIF with 3 deliveries + 1 failure |
| `tests/test_env.py` | 8 environment rule tests |
| Results | DQN 98.0% / Double DQN 97.2% mean success (3 seeds, 200 unseen episodes), best 99.5%, +3 shelves stress 63.5%, random 2.0% |

Correctness properties to preserve during refactoring:

- `terminated` (delivery / battery empty) is stored separately from
  `truncated` (step limit); DQN bootstraps truncated states only.
- Original reward rules and historical benchmark results are never
  overwritten; new experiments are reported alongside them.
- Saved `models/best_model.keras` stays loadable (21-feature state, v1).

## Issues found

1. **Generalization (main weakness).** Training used one fixed shelf layout;
   success falls 99.5% → 63.5% with 3 new shelves. Fix: domain randomization
   + unseen-layout evaluation (Phase D).
2. **Feature documentation inconsistency.** Two comments still said
   "15 values" / "adds 7 values"; the enhanced state is 21 values
   (8 + 5 + 4 + 4). Fixed in Phase B.
3. **Scenario overrides not validated.** `reset(options={...})` accepted
   pickup/drop/robot cells on shelves or outside the grid. Fixed in Phase B
   with explicit validation + tests.
4. **Checkpoints not resumable.** Only final model weights per run were
   saved. Fix: full training-state checkpoints (Phase E).
5. **Terminal-oriented demo.** Simulation logic and presentation were not
   separated. Fix: FastAPI simulation service + React simulator (Phases F–G).
6. **Evaluation scope.** No unseen-layout, random-start, low-battery or
   route-robustness suites. Fix: scenario suites (Phase D/H).
7. **Matplotlib rendering** is fine for GIFs/report figures, not for an
   interactive dashboard. Fix: Canvas renderer driven by backend state.
8. **No experiment registry.** Results live in one JSON file. Fix: SQLite
   experiment tracking with JSON/CSV export (Phase E).

## Non-issues (checked)

- No duplicated environment/agent implementations.
- Evaluation seeds (50,000+) never overlap training seeds.
- Best-model selection used evaluation success, then mean steps — recorded
  in `results/results.json`.
- No secrets, credentials, or absolute local paths in the repository.
