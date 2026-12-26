# Agent Design

## Agents

| Agent | Algorithm | State | Notes |
|---|---|---|---|
| Random | Uniform | — | Baseline (2.0% large-warehouse success) |
| Q-learning | Tabular Q-learning | 3 (x, y, carrying) | Small warehouse, 100% greedy |
| DQN (original) | DQN + replay + target net + curriculum | 21 enhanced | Best seed 338: 99.5% |
| Double DQN | Double DQN, same settings | 21 enhanced | Mean 97.2% over 3 seeds |
| Advanced | Dueling Double DQN + PER + 3-step returns + gradient clipping | 21 enhanced | Trained with domain randomization; see EXPERIMENTS.md |

All agents expose one interface (`select_action`, `predict`, `load_model`,
`save_model`, `get_action_values`, `get_metadata`) in
`backend/app/rl/agents.py`. Original agents are wrapped, never modified.

## State representation (v1, 21 features)

8 scaled base values (robot, pickup, drop coordinates ÷ 9; battery; carrying)
+ dx/dy and Manhattan distance to the current target + dx/dy to the charger
+ 4 obstacle flags + 4 per-action distance-change features. The base 8-value
state contains neither shelf nor charger positions; measured ablation:
0.0% success base vs 96.0% enhanced (same agent/seed). Any future feature
change requires its own ablation before adoption.

## Advanced agent choices

- **Dueling** streams separate "how good is this state" from "which action
  is better", which helps when many actions have similar value (open floor).
- **Prioritized replay** samples high-TD-error transitions more often, with
  importance-sampling weights (beta annealed 0.4 → 1.0) correcting the bias.
- **3-step returns** propagate the sparse +10/+20 rewards faster, with
  correct flushing at episode boundaries.
- **Domain randomization** is the main generalization fix: random valid
  layouts (12–18 shelves), random starts, battery 0.70–1.00. Training,
  validation (seeds 8000s) and final test (seeds 9000s) layouts are disjoint.
- **Safety layer** (optional, reported when it intervenes) vetoes certain
  collisions using the agent's own Q-values, detects loops, and checks
  battery feasibility via BFS. BFS/A* remain reference planners only.
