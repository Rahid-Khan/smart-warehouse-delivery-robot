# Technical Presentation Outline

1. **Problem** — autonomous parcel delivery in a warehouse: shelves,
   random pickup/drop, battery. Simulation, grid world, 4 actions.
2. **Environment design** — custom Gymnasium envs, seed S = 336, BFS
   connectivity guarantee, reward table, terminated vs truncated.
3. **RL fundamentals** — MDP, Q-learning update, exploration vs exploitation.
4. **Q-learning** — 100% on 6×6; why the table explodes on 10×10
   (408M Q-values ≈ 3.3 GB, no generalization).
5. **DQN vs Double DQN** — replay buffer, target network, overestimation;
   98.0% vs 97.2% mean over 3 seeds, best 99.5%, BFS optimum 15.9 steps.
6. **What actually mattered** — enhanced 21-feature state (0% → 96%
   ablation), curriculum; pickup reward not needed (honest null result).
7. **Weakness found** — 99.5% → 63.5% with 3 new shelves: layout memorization.
8. **Advanced agent** — Dueling Double DQN + prioritized replay + 3-step
   returns + domain randomization; identical-suite comparison
   (see EXPERIMENTS.md).
9. **Platform** — FastAPI simulation service + React operations dashboard;
   live simulator with Q-values, battery feasibility, BFS reference path;
   training laboratory; experiment registry.
10. **Limitations & future work** — simulation only, bounded randomization,
    single advanced seed, dynamic obstacles / multi-robot next.

Final release: white enterprise UI, backend-driven metrics, regenerated demo/figures — see `docs/FINAL_RELEASE_CHECKLIST.md`.
