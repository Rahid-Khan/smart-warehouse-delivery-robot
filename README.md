# Smart Warehouse Delivery Robot

**From Q-Table to Deep Q-Network** — CSC-342(L) Artificial Neural Networks &
Deep Learning, Major Semester Assignment (10 marks, individual).

| | |
|---|---|
| Student | Rahid Khan |
| Registration No. | 15336 |
| Seed S (last three digits) | **336** — shelves placed with seed 336; training seeds 336, 337, 338 |
| Instructor | Muhammad Salman, Lab Engineer, CUSIT Peshawar |

A robot must collect a parcel in a warehouse and deliver it without hitting
shelves or running out of battery. The environments are built from scratch
(no ready-made Gymnasium environment), then solved three ways: tabular
Q-learning on a small warehouse, and DQN / Double DQN on a large warehouse
with random pickup/drop cells and a battery.

## Results (summary)

Full numbers, plots and analysis are in `report/` and `results/results.json`.
Greedy evaluation (epsilon = 0) on episode seeds never used in training.

| Method | Warehouse | Success rate (%) | Collisions / episode | Mean steps |
|---|---|---|---|---|
| Random agent | Small | 2.0 | 26.77 | 99.2 |
| Q-learning | Small | **100.0** | 0.00 | 14.0 |
| Random agent | Large | 2.0 | 10.79 | 51.1 |
| DQN (mean of 3 seeds) | Large | **98.0** | 0.00 | 17.2 |
| Double DQN (mean of 3 seeds) | Large | **97.2** | 0.00 | 17.3 |
| Best model, 3 new shelves | Large | 63.5 | 0.00 | 29.3 |

Best single model: DQN seed 338, **99.5%** success, 17.4 mean steps
(BFS shortest-path optimum on the same 200 tasks: 15.9 steps).
Ablations (Double DQN, seed 336): base 8-value state **0.0%** success vs
96.0% enhanced; pickup reward removed **97.5%** vs 96.0% with it — the
pickup reward turned out not to be needed once the state and curriculum
were fixed, while the enhanced state was decisive.

## Warehouse Intelligence Platform (upgrade)

The assignment above is preserved exactly. On top of it, the project now
also runs as an interactive **autonomous warehouse robotics simulation
platform**: a FastAPI backend wrapping the same Python/Gymnasium engine,
and a React + TypeScript operations dashboard with a clean white enterprise interface.

![Interactive warehouse simulator](docs/screenshots/simulator.png)

Saved-model demonstration (3 deliveries + 1 honest failure):

![Demo animation](demo/demo.gif)

**Advanced agent.** Dueling Double DQN + Prioritized Experience Replay +
3-step returns, trained with **domain randomization** (random valid shelf
layouts, starts and battery levels) and validation-based best-checkpoint
selection. It targets the original model's measured weakness: layout
generalization (99.5% → 63.5% with 3 new shelves). Identical-suite results
are in `docs/EXPERIMENTS.md` and `results/advanced_results.json`; historical
assignment benchmarks above are unchanged.

**Dashboard pages:** Executive Overview · Interactive Warehouse Simulator
(live Q-values, battery feasibility, BFS reference path, guided demo
scenarios, movable pickup/drop) · AI Agent Laboratory · Training Laboratory
(genuine live training with pause/resume/cancel) · Path Planning
(BFS/A* vs learned policies) · Experiment Analytics (JSON/CSV export) ·
Model Management · Technical Documentation.

```bash
.venv/bin/pip install -r backend/requirements.txt
PYTHONPATH=.:backend KERAS_BACKEND=jax \
  .venv/bin/uvicorn app.main:app --app-dir backend --port 8000
cd frontend && npm install && npm run dev    # http://localhost:5173
```

Tests: `PYTHONPATH=.:backend KERAS_BACKEND=jax .venv/bin/python -m pytest
backend/tests -q` and `python tests/test_env.py`.
Docs: `docs/ARCHITECTURE.md`, `docs/AGENT_DESIGN.md`,
`docs/TRAINING_PIPELINE.md`, `docs/API_REFERENCE.md`,
`docs/EXPERIMENTS.md`, `docs/DEMO_GUIDE.md`, `docs/LIMITATIONS.md`, `docs/FINAL_RELEASE_CHECKLIST.md`.


## How to run (original assignment)

```bash
pip install -r requirements.txt

python warehouse_env.py     # Stage 1: build both envs, run check_env
python tests/test_env.py    # environment rule tests
python train_all.py         # Stages 2-4: train everything, save all outputs
python make_demo_gif.py     # Stage 5: demo/demo.gif from the saved best model
python demo_live.py --episodes 3            # run the saved model live
python demo_live.py --pickup 8 1 --drop 1 8 # instructor moves the cells
```

Or open `Smart_Warehouse_Delivery_Robot.ipynb` and run it top to bottom.

> Keras 3 uses TensorFlow by default. Without TensorFlow, the identical code
> runs on the JAX backend: `pip install keras jax` and set
> `KERAS_BACKEND=jax`. The saved `models/best_model.keras` loads under either.

## Project structure

| File | What it does |
|---|---|
| `warehouse_env.py` | Stage 1. `SmallWarehouseEnv` (6×6, 5 shelves, fixed pickup/drop, no battery) and `LargeWarehouseEnv` (10×10, 15 shelves, random pickup/drop, battery + charger). Both inherit `gymnasium.Env`, implement `reset()` / `step()` / `render()`, and pass `check_env`. Also holds the state-feature functions. |
| `q_learning.py` | Stage 2. Tabular Q-learning written from scratch, greedy evaluation. |
| `dqn.py` | Stage 3. DQN and Double DQN: replay buffer, target network, epsilon-greedy exploration, curriculum training, greedy evaluation, random baseline. |
| `train_all.py` | Runs Stages 2–4 end to end and writes every output below. |
| `plots.py` | Learning curves, learned-policy arrows, warehouse layouts. |
| `make_demo_gif.py` | Stage 5 animation: 3 deliveries + 1 failure, from the saved model. |
| `demo_live.py` | Stage 5 live demo; `--pickup` / `--drop` move the cells. |
| `tests/test_env.py` | Rule tests (rewards, battery, charger, collisions, connectivity). |
| `VIVA_GUIDE.md` | Plain-language explanation of every part + likely viva questions. |
| `models/q_table.npy` | Saved Q-table, shape (6, 6, 2, 4). |
| `models/best_model.keras` | Best DQN/Double DQN model across the 6 training runs. |
| `results/` | `results.json`, `results_table.csv`, `histories.json`, all plots. |
| `demo/demo.gif` | Demonstration animation. |
| `report/` | 5–6 page PDF report + its editable source. |
| `backend/app/` | Platform backend: FastAPI API, advanced agent, domain randomization, planners/safety, training jobs, experiment store. |
| `frontend/src/` | React + TypeScript dashboard (Canvas warehouse simulator). |
| `experiments/train_advanced.py` | Advanced-agent training + identical-suite evaluation. |
| `docs/` | Architecture, audit, roadmap, agent/training/API/experiment/demo/limitations docs + screenshots. |

## Design decisions (exactly as specified, plus the two allowed improvements)

**Rules.** Actions up/down/left/right. Step −1; wall/shelf collision −5
(robot stays in place); pickup +10 (automatic on arrival); delivery +20
(episode ends); battery empty −20 (episode ends). Event rewards *replace*
the step reward. Step limits 100 (small) / 200 (large). Large-warehouse
battery starts at 1.0, falls 0.02 per step (so 50 steps between charges),
and the single charger refills it to 1.0 on arrival.

**Shelf placement.** Seed S = 336. Layouts are rejection-sampled until a
breadth-first search proves every free cell reaches every other free cell,
so pickup, drop and charger can never be walled off.

**States.** Small: `(robot x, robot y, carrying)` — pickup/drop are fixed,
so they carry no information. Large: the brief's 8 values
`(robot x, y, pickup x, y, drop x, y, battery, carrying)`, all scaled to
[0, 1] before entering the network.

**Improvement 1 — enhanced state (tested with and without).** The 8-value
state contains neither the shelf positions nor the charger position. The
enhanced 21-value state adds: dx/dy and Manhattan distance to the current
target (pickup before carrying, drop after), dx/dy to the charger, 4
obstacle flags (wall/shelf immediately up/down/left/right), and 4 values for
how the target distance would change under each action. Stage 4 trains the
same Double DQN on the base 8 values to measure the difference.

**Improvement 2 — curriculum (smaller grids first).** The first 20% of DQN
episodes run on a 6×6 warehouse with large-warehouse rules, the next 20% on
8×8, the remaining 60% on the real 10×10. Shorter trips reach the +10/+20
rewards far more often early, so the network first learns "head for the
target", then refines on the full problem. Coordinates are scaled by grid
size, so one network transfers across phases.

**Fair DQN vs Double DQN comparison.** Identical network (21 → 128 → 128 → 4,
ReLU, Huber loss, Adam lr 0.001), replay buffer (50,000), batch 64, gamma
0.97, epsilon 1.0 → 0.05, target-network sync every 500 steps, same episode
count, seeds 336/337/338 for both. The *only* difference is the target:
DQN takes `max` over the target network; Double DQN lets the online network
choose the best next action and the target network value it.

**Experiments (Stage 4).** (a) base vs enhanced state; (b) pickup reward
removed (+10 → 0), same seed and settings; (c) stress test — 3 new shelves
added to the trained layout, best model evaluated with no retraining.

## Q-table size: why a table fails on the large warehouse

* Small: 6 × 6 robot cells × 2 carrying values = **72 states × 4 actions =
  288 Q-values**. Trivial.
* Large: robot 100 cells × pickup 100 × drop 100 × battery (1.00, 0.98, …,
  0.00 = 51 values) × carrying 2 = **102,000,000 states × 4 actions =
  408,000,000 Q-values ≈ 3.3 GB** at 8 bytes each — and that still ignores
  shelf layouts, treats a continuous battery as 51 steps, and would need
  every one of those states visited many times to learn anything. A neural
  network instead *generalises*: similar states get similar Q-values, so
  21 inputs and ~20k weights replace 408 million table entries.

## Honesty notes

* No lab code was reused; the environments, Q-learning and DQN/Double DQN
  are implemented in this project from the brief's rules.
* Marks are for correct work and honest reasoning: the failure episode is
  kept in the demo GIF, and the report discusses instability and limits
  plainly, including where the robot is *not* ready for a real warehouse.
