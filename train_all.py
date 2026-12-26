"""
Run the whole project end to end and save every deliverable:

  Stage 2  Q-learning on the small warehouse  -> models/q_table.npy,
           results/q_learning_curve.png, results/q_policy.png
  Stage 3  DQN and Double DQN on the large warehouse, seeds S, S+1, S+2
           (336, 337, 338) -> models/best_model.keras,
           results/dqn_learning_curves.png
  Stage 4  Experiments: (a) enhanced state vs base 8-value state,
           (b) pickup reward removed, (c) stress test with 3 new shelves
           -> results/results.json, results/results_table.csv

Usage:
    python train_all.py                 # full run (the submitted results)
    python train_all.py --episodes 300  # quick smoke run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from dqn import evaluate_agent, evaluate_random, train_dqn
from plots import (plot_dqn_curves, plot_layouts, plot_policy,
                   plot_q_learning_curve)
from q_learning import evaluate_q, train_q_learning

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS = [336, 337, 338]          # S, S+1, S+2 for registration number 15336
EVAL_EPISODES = 200
EVAL_SEED = 50_000               # never used in training


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3000,
                        help="training episodes per DQN run (default 3000)")
    parser.add_argument("--epsilon-decay-episodes", type=int, default=2000)
    args = parser.parse_args()
    started = time.time()

    for folder in ("models", "results", "demo"):
        os.makedirs(os.path.join(ROOT, folder), exist_ok=True)

    results = {"seed_S": 336, "registration_no": "15336",
               "dqn_episodes_per_run": args.episodes,
               "eval_episodes": EVAL_EPISODES, "eval_seed_start": EVAL_SEED}
    histories = {}

    # ---------------------------------------------------------- Stage 2: Q
    print("== Stage 2: tabular Q-learning (small 6x6) ==", flush=True)
    Q, q_history = train_q_learning(episodes=8000, seed=336)
    np.save(os.path.join(ROOT, "models", "q_table.npy"), Q)
    results["q_learning"] = evaluate_q(Q, episodes=100)
    results["q_learning"]["train_success_last_500"] = \
        float(np.mean(q_history["successes"][-500:]))
    histories["q_learning"] = q_history
    plot_q_learning_curve(q_history,
                          os.path.join(ROOT, "results", "q_learning_curve.png"))
    plot_policy(Q, os.path.join(ROOT, "results", "q_policy.png"))
    plot_layouts(os.path.join(ROOT, "results", "warehouse_layouts.png"))
    print("Q-learning greedy 100:", results["q_learning"]["greedy_100"],
          flush=True)

    # Shortest-possible-path benchmark (BFS) on the evaluation episodes:
    # how many steps would a perfect planner need on the same tasks?
    from collections import deque
    from warehouse_env import LargeWarehouseEnv
    bench_env = LargeWarehouseEnv(layout_seed=336)
    def bfs_steps(start, goal):
        queue, seen = deque([(start, 0)]), {start}
        while queue:
            (x, y), d = queue.popleft()
            if (x, y) == goal:
                return d
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nxt = (x + dx, y + dy)
                if nxt not in seen and not bench_env.is_blocked(*nxt):
                    seen.add(nxt)
                    queue.append((nxt, d + 1))
    optimal = []
    for ep in range(EVAL_EPISODES):
        _, info = bench_env.reset(seed=EVAL_SEED + ep)
        optimal.append(bfs_steps(info["robot"], info["pickup"])
                       + bfs_steps(info["pickup"], info["drop"]))
    results["optimal_bfs_mean_steps"] = float(np.mean(optimal))
    print("BFS optimal mean steps:", results["optimal_bfs_mean_steps"], flush=True)

    # ------------------------------------------------- random baselines
    print("== Random-agent baselines ==", flush=True)
    results["random_small"] = evaluate_random(episodes=100, seed=EVAL_SEED,
                                              large=False)
    results["random_large"] = evaluate_random(episodes=EVAL_EPISODES,
                                              seed=EVAL_SEED, large=True)
    print(results["random_small"], results["random_large"], flush=True)

    # ------------------------------------------- Stage 3: DQN vs Double DQN
    agents = {}      # (method, seed) -> agent, kept for best-model selection
    for method, double in [("DQN", False), ("Double DQN", True)]:
        results[method] = {"per_seed": {}}
        histories[method] = []
        for seed in SEEDS:
            print(f"== Stage 3: {method}, seed {seed} ==", flush=True)
            agent, history = train_dqn(
                double=double, seed=seed, episodes=args.episodes,
                epsilon_decay_episodes=args.epsilon_decay_episodes,
                feature_kind="enhanced", label=f"{method} seed {seed}")
            evaluation = evaluate_agent(agent, episodes=EVAL_EPISODES,
                                        seed=EVAL_SEED,
                                        feature_kind="enhanced")
            results[method]["per_seed"][str(seed)] = evaluation
            histories[method].append(history)
            agents[(method, seed)] = agent
            print(f"{method} seed {seed} eval: {evaluation}", flush=True)
            # Checkpoint after every run so an interrupted session loses
            # at most the run in progress.
            os.makedirs(os.path.join(ROOT, "models", "checkpoints"),
                        exist_ok=True)
            agent.online.save(os.path.join(
                ROOT, "models", "checkpoints",
                f"{method.replace(' ', '_').lower()}_seed{seed}.keras"))
            save_json(results, os.path.join(ROOT, "results", "results.json"))
            save_json(histories, os.path.join(ROOT, "results", "histories.json"))

        per_seed = list(results[method]["per_seed"].values())
        results[method]["mean"] = {
            key: float(np.mean([r[key] for r in per_seed]))
            for key in ("success_rate", "mean_steps", "mean_collisions",
                        "mean_return")}
        results[method]["success_rate_std"] = \
            float(np.std([r["success_rate"] for r in per_seed]))

    plot_dqn_curves({m: histories[m] for m in ("DQN", "Double DQN")},
                    os.path.join(ROOT, "results", "dqn_learning_curves.png"))

    # Best single model across all six runs (success first, then fewer steps).
    best_key = max(agents, key=lambda k: (
        results[k[0]]["per_seed"][str(k[1])]["success_rate"],
        -results[k[0]]["per_seed"][str(k[1])]["mean_steps"]))
    best_agent = agents[best_key]
    best_agent.online.save(os.path.join(ROOT, "models", "best_model.keras"))
    results["best_model"] = {"method": best_key[0], "seed": best_key[1],
                             "evaluation": results[best_key[0]]["per_seed"][str(best_key[1])],
                             "feature_kind": "enhanced", "state_size": 21}
    print("Best model:", results["best_model"], flush=True)

    # --------------------------------------- Stage 4a: state ablation
    print("== Stage 4a: base 8-value state (no enhancement), Double DQN, "
          "seed 336 ==", flush=True)
    base_agent, base_history = train_dqn(
        double=True, seed=336, episodes=args.episodes,
        epsilon_decay_episodes=args.epsilon_decay_episodes,
        feature_kind="base", label="Double DQN base-state seed 336")
    results["ablation_base_state"] = evaluate_agent(
        base_agent, episodes=EVAL_EPISODES, seed=EVAL_SEED, feature_kind="base")
    histories["ablation_base_state"] = base_history
    print("Base-state eval:", results["ablation_base_state"], flush=True)

    # --------------------------------------- Stage 4b: reward ablation
    print("== Stage 4b: pickup reward removed (+10 -> 0), Double DQN, "
          "seed 336 ==", flush=True)
    no_pickup_agent, no_pickup_history = train_dqn(
        double=True, seed=336, episodes=args.episodes,
        epsilon_decay_episodes=args.epsilon_decay_episodes,
        feature_kind="enhanced", pickup_reward=0.0,
        label="Double DQN no-pickup-reward seed 336")
    results["ablation_no_pickup_reward"] = evaluate_agent(
        no_pickup_agent, episodes=EVAL_EPISODES, seed=EVAL_SEED,
        feature_kind="enhanced", pickup_reward=0.0)
    histories["ablation_no_pickup_reward"] = no_pickup_history
    print("No-pickup-reward eval:", results["ablation_no_pickup_reward"],
          flush=True)

    # --------------------------------------- Stage 4c: stress test
    print("== Stage 4c: stress test, best model + 3 new shelves, "
          "no retraining ==", flush=True)
    results["stress_test_3_extra_shelves"] = evaluate_agent(
        best_agent, episodes=EVAL_EPISODES, seed=EVAL_SEED,
        feature_kind="enhanced", extra_shelves=3)
    print("Stress eval:", results["stress_test_3_extra_shelves"], flush=True)

    # ------------------------------------------------------------- outputs
    results["runtime_minutes"] = round((time.time() - started) / 60, 1)
    save_json(results, os.path.join(ROOT, "results", "results.json"))
    save_json(histories, os.path.join(ROOT, "results", "histories.json"))

    rows = [
        ("Random agent", "Small", results["random_small"]),
        ("Q-learning", "Small", results["q_learning"]["greedy_100"]),
        ("Random agent", "Large", results["random_large"]),
        ("DQN (mean of 3 seeds)", "Large", results["DQN"]["mean"]),
        ("Double DQN (mean of 3 seeds)", "Large", results["Double DQN"]["mean"]),
        ("Best model, 3 new shelves", "Large",
         results["stress_test_3_extra_shelves"]),
    ]
    with open(os.path.join(ROOT, "results", "results_table.csv"), "w",
              newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Warehouse", "Success rate (%)",
                         "Collisions per episode", "Mean steps"])
        for method, warehouse, r in rows:
            writer.writerow([method, warehouse,
                             round(r["success_rate"] * 100, 1),
                             round(r["mean_collisions"], 2),
                             round(r["mean_steps"], 1)])
    print("\nResults table:")
    for method, warehouse, r in rows:
        print(f"  {method:34s} {warehouse:5s} success "
              f"{r['success_rate'] * 100:5.1f}%  collisions "
              f"{r['mean_collisions']:.2f}  steps {r['mean_steps']:.1f}")
    print(f"Done in {results['runtime_minutes']} minutes.")


if __name__ == "__main__":
    main()
