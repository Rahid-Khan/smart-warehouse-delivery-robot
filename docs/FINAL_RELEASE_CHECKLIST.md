# Final Release Checklist

Verified 26 December 2026 (white-UI + correctness pass).

## Assignment compliance (CSC-342, seed S = 336)

- [x] Stage 1 — custom Gymnasium envs, `reset/step/render`, `check_env`
  passes, 6×6/5 shelves + 10×10/15 shelves, rewards/battery/charger,
  BFS connectivity guarantee
- [x] Stage 2 — tabular Q-learning, learning curve, policy before/after
  pickup, 100 greedy episodes (100%), Q-table sizes (288 vs 408M)
- [x] Stage 3 — DQN replay + target network, scaled inputs, Double DQN,
  seeds 336/337/338, state-enhancement ablation
- [x] Stage 4 — reward-modification experiment, +3 shelves stress test,
  results table, analysis within 400 words
- [x] Stage 5 — demo GIF (3 deliveries + 1 failure), live saved-model demo,
  instructor-movable pickup/drop
- [x] Submission — notebook + Python project, README, `q_table.npy`,
  `best_model.keras`, 5-page PDF report (verified page count),
  demo animation, ZIP `15336_RahidKhan.zip`

## Platform correctness

- [x] Advanced-agent results and caveats preserved (one seed, larger
  budget; no algorithm-only claim)
- [x] Train/validation/test layout seeds disjoint; checkpoint selection on
  validation only; greedy evaluation; Wilson CIs in results JSON
- [x] No hardcoded dashboard metrics (collisions now backend-driven)
- [x] Backend registry refresh lifecycle (no `__init__` re-calls)
- [x] Invalid scenario cells rejected (422); one training job at a time
- [x] Frontend split into components/pages; only installed deps claimed

## White interface

- [x] White design system on all 8 pages (bg #F8FAFC, white sidebar/cards,
  text #172033, blue #2563EB, success #16A36A, warning #D97706,
  error #DC2626)
- [x] Light warehouse canvas with persistent legend; robot movement
  synchronized with backend state only
- [x] Screenshots regenerated (`docs/screenshots/`); responsive layout
  checked at desktop and 480px widths

## Verification

- [x] Environment tests pass (9)
- [x] Backend/platform tests pass (12)
- [x] Frontend TypeScript + production build pass
- [x] Live API + dashboard end-to-end smoke (health, models, simulator
  steps, path planning, analytics)
