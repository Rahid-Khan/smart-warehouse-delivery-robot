# Viva Guide — Smart Warehouse Delivery Robot (CSC-342L)

Read this until you can explain every section without looking. The instructor
will run your saved model live, may move the pickup/drop cell, and will ask
how the code works. Everything below matches the code in this repo exactly.

**Your numbers:** registration 15336 → seed **S = 336**. Shelves placed with
seed 336. Training seeds **336, 337, 338**.

---

## 1. The whole project in 30 seconds

"I built two warehouse simulators from scratch as Gymnasium environments.
On the small 6×6 warehouse with fixed pickup and drop, I trained tabular
Q-learning — 72 states, 288 Q-values — and it delivers every time. On the
large 10×10 warehouse the pickup and drop move every episode and there is a
battery, so a table would need 408 million entries. Instead I trained DQN
and Double DQN — a neural network that takes the state and outputs a Q-value
for each of the 4 actions — with a replay buffer and a target network, over
three seeds, and compared them fairly. Then I ran three controlled
experiments: enhanced state vs base state, pickup reward removed, and a
stress test with 3 new shelves and no retraining."

## 2. Stage 1 — The environment (`warehouse_env.py`)

- One base class holds all rules; `SmallWarehouseEnv` and
  `LargeWarehouseEnv` only set size, shelves, battery and randomisation.
  That way the rules cannot drift apart between the two warehouses.
- `reset(seed=...)` starts an episode; `step(action)` returns
  `(observation, reward, terminated, truncated, info)` — the Gymnasium API.
  *Terminated* = delivery or battery empty (a real ending).
  *Truncated* = step limit hit (100 small / 200 large, an artificial ending).
  The distinction matters in DQN: for a truncated episode we still bootstrap
  the value of the next state; for a terminated one we do not.
- Actions: 0 up, 1 down, 2 left, 3 right. Coordinates (x = column, y = row,
  origin top-left).
- Rewards: step −1; collision −5 and the robot stays in place; pickup +10
  automatic on arrival; delivery +20, episode ends; battery empty −20,
  episode ends. Event rewards **replace** the −1, they are not added to it.
- Battery: starts 1.0, −0.02 per step → **50 steps** between charges. The
  charger (bottom-left, (0, 9)) refills to 1.0 when the robot steps on it.
  Delivery is checked before battery-empty, so delivering on the exact step
  the battery hits zero still counts as a delivery.
- Shelf placement with seed 336 uses rejection sampling: draw a layout,
  run breadth-first search, keep it only if **every** free cell reaches every
  other free cell. So pickup/drop/charger can never be walled off — this is
  how "every cell must remain reachable" is guaranteed, not just hoped.
- `render()` draws shelves, parcel (P), drop (D), charger (⚡), robot (R),
  a carrying indicator and the battery. `render_mode="rgb_array"` returns
  pixels (used for the GIF); `"human"` shows a window (live demo).
- Both environments pass Gymnasium's `check_env`, and `tests/test_env.py`
  tests each reward rule, the battery, the charger and connectivity.

**If asked "why is the small state only 3 values but the large state 8?"**
Small pickup/drop are fixed, so they never change — putting constants in the
state adds table size for zero information. In the large warehouse they move
every episode, so the robot must be told where they are; battery and carrying
complete the 8 values.

## 3. Stage 2 — Q-learning (`q_learning.py`)

- Q-table shape **(6, 6, 2, 4)**: robot x, robot y, carrying, action.
  72 states × 4 actions = **288 values**.
- Update: `Q(s,a) += alpha * (r + gamma * max Q(s',:) − Q(s,a))`,
  alpha = 0.1, gamma = 0.99. The bracket is the TD error: how wrong the old
  estimate was. Terminal states use target = r only (no future).
- Exploration is epsilon-greedy: epsilon starts 1.0 (pure random) and decays
  ×0.9995 per episode to a floor of 0.05. 8,000 training episodes.
- Q-learning is **off-policy**: behaviour is epsilon-greedy, but the update
  uses `max` over next actions — it learns the value of the greedy policy.
- Result: greedy policy delivers in 14 steps, 0 collisions, 100/100 episodes.
  Honest note: the small warehouse is deterministic, so all 100 greedy
  episodes are identical. That is why I also evaluated 100 episodes with a
  **random robot start** — still 100% — to prove the policy is good
  everywhere, not just on one path. The policy plot shows the greedy arrow
  in every cell before pickup (arrows lead to P) and after pickup (to D);
  notice they are different policies — that is why `carrying` is in the state.
- **Why a table fails on the large warehouse:** robot 100 × pickup 100 ×
  drop 100 × battery 51 values (1.00, 0.98, …, 0.00) × carrying 2 =
  102,000,000 states × 4 = **408,000,000 Q-values ≈ 3.3 GB**, and each would
  need many visits to learn. Worse, a table cannot generalise: a state never
  visited has Q = 0 for every action. A network shares structure across
  similar states, so it can act sensibly in states it has never seen exactly.

## 4. Stage 3 — DQN and Double DQN (`dqn.py`)

**The network:** 21 inputs → 128 ReLU → 128 ReLU → 4 outputs (one Q-value per
action, linear output because Q can be negative). Huber loss (robust to the
large TD errors early in training), Adam, learning rate 0.001.

**Why the three DQN ingredients exist:**
1. **Replay buffer (50,000 transitions).** Consecutive steps are highly
   correlated; training on them in order makes the network chase its own
   tail. Sampling random batches of 64 breaks that correlation and reuses
   each experience many times.
2. **Target network.** The TD target contains the network's own prediction.
   If the same network produces the target and is updated toward it every
   step, the target moves constantly and learning can diverge. A separate
   target network, copied from the online network every 500 steps, holds the
   target still between syncs.
3. **Epsilon-greedy exploration**, epsilon 1.0 → 0.05 linearly over the first
   2,000 of 3,000 episodes. Without exploration the robot never discovers
   the +10/+20 rewards; with too much late exploration it never refines.

**Double DQN in one line:** plain DQN uses `max` over the target network,
so the same values both *choose* and *score* the best next action — noise
that happens to be positive gets selected, so Q-values are systematically
**overestimated**. Double DQN splits the jobs: the **online** network picks
`argmax` action, the **target** network values that action. Everything else
is identical, which is what makes the 3-seed comparison fair.

**Input scaling:** coordinates divided by 9, battery and carrying already in
[0, 1], direction features in [−1, 1]. If raw coordinates (0–9) entered next
to battery (0–1), the large inputs would dominate the first layer's
activations and gradients.

**Enhanced state (improvement 1, 21 values):** the scaled 8, plus dx/dy and
Manhattan distance to the *current* target (pickup, then drop), dx/dy to the
charger, 4 obstacle flags, and 4 per-action distance changes. Justification:
the brief's 8 values contain **neither the shelf positions nor the charger**,
so a base-state robot is effectively blind and must memorise the layout; and
an MLP must otherwise learn subtraction/sign from raw coordinates. These are
quantities a real robot computes from its map and sensors. They do not give
away the answer: going around a shelf often means moving *farther* from the
target first, and the network still has to learn when. Stage 4 measures the
same agent without them.

**Curriculum (improvement 2):** first 20% of episodes on 6×6, next 20% on
8×8 (both with large-warehouse rules: random pickup/drop, battery, charger),
final 60% on 10×10. Short trips hit the sparse +10/+20 rewards far more
often, so "head for the target" is learned before the full problem. Early
pilots without the curriculum and enhanced state reached only ~5% success —
the robot learned to avoid collisions but wandered until the battery died.
That failure is reported honestly in the report; it is exactly the sparse-
reward exploration problem the curriculum solves.

**Gamma = 0.97** (not 0.99): trips are ~15–25 steps; 0.97 keeps the
delivery reward visible across that horizon (0.97^20 ≈ 0.54) while making
the −1 step cost matter enough to prefer short paths. **Train every 4 steps**
on a batch of 64 — standard DQN practice, balances learning against compute.
**Warmup 1,000 steps** before learning starts, so early batches are not all
from the same few random episodes.

## 5. Stage 4 — Experiments

- **Base vs enhanced state:** same Double DQN, seed 336, only the state
  changes (8 vs 21 values). Measured: base state **0.0%** greedy success
  (50.0 steps, battery death every episode) vs **96.0%** enhanced. The base
  robot is blind to shelves/charger and never learned a usable policy —
  the enhanced state was the single most important design decision.
- **Pickup reward removed (+10 → 0):** measured **97.5%** success, 17.0
  steps, vs 96.0% / 17.5 steps with the pickup reward (same seed/settings).
  Surprising but honest: once the state tells the robot the target direction
  and the curriculum makes deliveries frequent, the +20 delivery reward plus
  the −1 step cost already teach prompt pickup; the +10 shaping reward was
  not needed. Training curves were nearly identical throughout.
- **Stress test (+3 shelves, no retraining):** best model drops from
  **99.5% to 63.5%** success (29.3 steps, still 0 collisions). It never
  crashes into the new shelves — obstacle flags work — but it loops/detours
  until the battery dies, showing it partly memorised routes in the old
  layout. This is the clearest limitation to state in the viva.
- **Results table:** random baselines show the task is not trivially solved
  by luck; BFS shortest-path mean steps show how close the learned policy is
  to optimal path length.

## 6. Stage 5 — Demo

- `demo/demo.gif`: 3 deliveries with different random pickup/drop cells,
  plus one failure episode (kept in deliberately — the brief asks for it and
  honest reporting is in the rubric).
- Live: `python demo_live.py --episodes 3`. If the instructor moves the
  cells: `python demo_live.py --pickup X Y --drop X Y`. This works because
  pickup/drop positions are *inputs* to the network, and training randomised
  them every episode — the model learned a general skill, not one route.
  Moving a cell onto a shelf or wall is the one invalid case; say so plainly.
- Saved artefacts: `models/q_table.npy` (shape 6,6,2,4) and
  `models/best_model.keras` (**DQN, seed 338, 99.5%** — best of the 6
  DQN/Double runs by greedy success, then fewest steps). DQN mean 98.0%
  vs Double DQN mean 97.2% across seeds: with the enhanced state removing
  most ambiguity, Double DQN's overestimation correction had little left
  to fix, and the difference is within seed-to-seed variation.

## 7. Likely viva questions — short answers

- **"What is a Q-value?"** Expected discounted future reward for taking that
  action in that state and acting well afterwards.
- **"Why discount (gamma)?"** Future reward is worth less than immediate;
  also guarantees finite values and makes the robot prefer finishing sooner.
- **"Why does the robot not just always move toward the target?"** Shelves:
  the greedy direction is often blocked, and detours temporarily increase
  distance. Q-values capture the long-term cost, not just the next step.
- **"What happens if epsilon stays at 1? / 0?"** Always random: never uses
  what it learned. Always greedy from the start: never discovers pickup/
  delivery, Q stays near zero, policy is arbitrary.
- **"Why Huber loss, not MSE?"** Early TD errors are huge; MSE squares them
  and gradients explode. Huber is quadratic for small errors, linear for
  large — stable.
- **"Why ReLU and a linear output?"** ReLU hidden layers learn non-linear
  state features without vanishing gradients; Q-values are unbounded reals,
  so the output must not be squashed by sigmoid/softmax.
- **"How do you know it didn't just memorise?"** Pickup/drop random every
  episode; evaluation on unseen episode seeds; stress test with new shelves;
  live demo with moved cells. Memorisation of the shelf layout is still
  partly possible — that is a stated limitation.
- **"Is it ready for a real warehouse?"** No. Perfect grid world, exact
  position knowledge, no sensor noise, no moving people/forklifts, one
  parcel, one robot, battery model is linear, collisions are free except
  reward. It is a correct simulation study, not a deployable controller.
- **"What would you improve next?"** Prioritised replay, dueling network,
  n-step returns, randomised shelf layouts during training (domain
  randomisation) for layout generalisation, and a safety layer that vetoes
  collision actions regardless of Q-values.
- **"Which parts are reused lab code?"** None. Environment, Q-learning,
  replay buffer, DQN/Double DQN and evaluation are implemented in this
  project from the brief. Gymnasium/Keras provide the Env API and network
  layers only.

## Platform upgrade (after the assignment)

**What was added?** The original assignment is unchanged. On top of it: an
advanced agent (Dueling Double DQN + prioritized replay + 3-step returns)
trained with domain randomization, a FastAPI backend, and a React dashboard
with a live warehouse simulator, training laboratory, path-planning
comparison, and experiment analytics.

**Why domain randomization?** The original model memorized one shelf layout:
99.5% success normally, 63.5% with 3 new shelves. Training across many
random valid layouts (plus random starts/battery) teaches navigation
instead of one map. Training, validation, and final-test layouts are
disjoint seed ranges, and the best checkpoint is selected on validation —
never on the final test set.

**Dueling / PER / n-step in one line each.** Dueling separates state value
from action advantage. Prioritized replay replays surprising transitions
(high TD error) more often, with importance weights correcting the bias.
3-step returns propagate sparse rewards faster than 1-step targets.

**Is BFS cheating?** No — BFS/A* are shown only as a reference optimum.
Learned-policy results never use the planner; the optional safety layer
only vetoes certain collisions and reports every intervention.

**How do I run the platform?** Backend uvicorn on port 8000, frontend
`npm run dev` on 5173 (exact commands in README / docs/DEMO_GUIDE.md).

### Final release (white UI) — what changed last?
Only presentation and correctness, not the agents or results: the dashboard
was redesigned to a clean white enterprise interface, the demo GIF and
figures were regenerated in the same palette, the Overview collisions metric
is now read from backend evaluation data (nothing hardcoded), the backend
model registry refreshes through a proper method, and the frontend was split
into components/pages. All benchmark numbers are unchanged; see
`docs/FINAL_RELEASE_CHECKLIST.md`.
