"""
Controlled experiment: advanced agent vs original best model.

Trains Dueling Double DQN + PER + N-step with domain randomization
(seed 336; validation-based best-checkpoint selection every 500 episodes), then evaluates
BOTH agents on identical scenario suites:
  original   seed-336 layout, the historical 200 evaluation episodes
  validation 20 unseen layouts (seeds 8000-8019) x 10 episodes
  test       20 unseen layouts (seeds 9000-9019) x 10 episodes
Historical assignment results are preserved; this writes separate files:
  models/advanced_agent.weights.h5 (+ .json metadata)
  results/advanced_results.json
  results/experiments.db (SQLite experiment store)

Usage (from repo root):
  PYTHONPATH=.:backend KERAS_BACKEND=jax python experiments/train_advanced.py
  ... --episodes 300   # smoke run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np

from warehouse_env import LargeWarehouseEnv, enhanced_features

from app.experiments.store import ExperimentStore
from app.rl.agents import AdvancedAgentWrapper, KerasModelAgent
from app.rl.domain import evaluate_on_suite
from app.training.runner import TrainConfig, TrainingJob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=336)
    args = parser.parse_args()
    started = time.time()

    store = ExperimentStore(os.path.join(ROOT, "results", "experiments.db"))
    config = TrainConfig(seed=args.seed, episodes=args.episodes,
                         domain_randomization=True)
    run_id = store.create_run("Dueling Double DQN + PER + N-step",
                              args.seed, config.to_dict())
    job = TrainingJob(config,
                      os.path.join(ROOT, "models", "advanced_checkpoint"),
                      store=store, run_id=run_id)
    print(f"Training advanced agent: {args.episodes} episodes, "
          f"domain randomization, run {run_id}", flush=True)
    job.start()
    last = 0
    while job.status in ("created", "running", "paused"):
        time.sleep(10)
        progress = job.progress()
        if progress["episode"] - last >= 250:
            last = progress["episode"]
            print(f"  episode {progress['episode']}/{args.episodes} "
                  f"eps={progress['epsilon']:.2f} recent success="
                  f"{(progress['recent_success_rate'] or 0):.1%}", flush=True)
    job.join()
    print("Training status:", job.status, job.error or "", flush=True)
    if job.status != "completed":
        raise SystemExit(1)

    agent = job.agent
    weights = os.path.join(ROOT, "models", "advanced_agent.weights.h5")
    agent.save(weights)
    advanced = AdvancedAgentWrapper(agent)
    original = KerasModelAgent(
        os.path.join(ROOT, "models", "best_model.keras"),
        "Original DQN (seed 338)", "DQN")

    results = {"run_id": run_id, "config": config.to_dict(),
               "best_episode": job.best_episode,
               "best_validation_success": job.best_validation,
               "training_minutes": round((time.time() - started) / 60, 1),
               "history": job.history, "suites": {}}
    for suite in ("original", "validation", "test"):
        results["suites"][suite] = {
            "original_dqn": evaluate_on_suite(
                lambda s, e: original.select_action(s), suite,
                enhanced_features),
            "advanced": evaluate_on_suite(
                lambda s, e: advanced.select_action(s), suite,
                enhanced_features),
        }
        for name, r in results["suites"][suite].items():
            print(f"{suite:10s} {name:14s} success {r['success_rate']:.1%} "
                  f"CI95 [{r['success_ci95'][0]:.1%}, {r['success_ci95'][1]:.1%}] "
                  f"steps {r['mean_steps']:.1f} collisions "
                  f"{r['mean_collisions']:.2f}", flush=True)

    # Historical stress layout (+3 shelves on seed-336) for both agents.
    def stress(act):
        env = LargeWarehouseEnv(layout_seed=336, extra_shelves=3)
        wins, steps, hits = [], [], []
        for ep in range(200):
            obs, _ = env.reset(seed=50_000 + ep)
            done = False
            while not done:
                obs, _, terminated, truncated, info = env.step(
                    act(enhanced_features(obs, env)))
                done = terminated or truncated
            wins.append(float(info["delivered"]))
            steps.append(info["steps"])
            hits.append(info["collisions"])
        return {"success_rate": float(np.mean(wins)),
                "mean_steps": float(np.mean(steps)),
                "mean_collisions": float(np.mean(hits)), "episodes": 200}

    results["suites"]["stress_3_extra_shelves"] = {
        "original_dqn": stress(lambda s: original.select_action(s)),
        "advanced": stress(lambda s: advanced.select_action(s)),
    }
    print("stress     ", results["suites"]["stress_3_extra_shelves"],
          flush=True)

    state = enhanced_features(
        LargeWarehouseEnv(layout_seed=336).reset(seed=1)[0],
        LargeWarehouseEnv(layout_seed=336))
    results["inference_latency_ms"] = {
        "original_dqn": original.inference_latency_ms(state),
        "advanced": advanced.inference_latency_ms(state),
    }
    out = os.path.join(ROOT, "results", "advanced_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {weights} and {out} "
          f"in {results['training_minutes']} minutes", flush=True)


if __name__ == "__main__":
    main()
