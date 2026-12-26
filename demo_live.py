"""
Stage 5 - Run the saved best model live (for the demonstration / viva).

Examples:
    python demo_live.py                      # random pickup/drop, animated
    python demo_live.py --pickup 8 1 --drop 1 8
    python demo_live.py --episodes 5 --no-render   # text-only, 5 deliveries

The instructor may move the pickup or drop cell during the demo: pass the new
cells with --pickup / --drop and the same saved model handles them, because
pickup/drop positions are part of the state the network was trained on.
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np

from warehouse_env import ACTION_NAMES, LargeWarehouseEnv, enhanced_features

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "best_model.keras")


def run_episode(model, env, seed: int, pickup=None, drop=None, render=False,
                delay: float = 0.25):
    options = {}
    if pickup:
        options["pickup"] = tuple(pickup)
    if drop:
        options["drop"] = tuple(drop)
    obs, info = env.reset(seed=seed, options=options or None)
    print(f"Episode: robot {info['robot']}  pickup {info['pickup']}  "
          f"drop {info['drop']}  charger {info['charger']}")
    done, total = False, 0.0
    while not done:
        state = enhanced_features(obs, env)
        q_values = np.asarray(model(state[None, :], training=False))[0]
        action = int(np.argmax(q_values))
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        print(f"  step {info['steps']:3d}  {ACTION_NAMES[action]:5s}  "
              f"reward {reward:+5.0f}  battery {info['battery']:.2f}  "
              f"carrying {'yes' if info['carrying'] else 'no':3s}  "
              f"event {info['event']}")
        if render:
            env.render()
            time.sleep(delay)
        done = terminated or truncated
    outcome = "DELIVERED" if info["delivered"] else f"FAILED ({info['event']})"
    print(f"  -> {outcome} in {info['steps']} steps, "
          f"{info['collisions']} collisions, return {total:.0f}\n")
    return info["delivered"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--pickup", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--drop", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--no-render", action="store_true",
                        help="text-only output (no animation window)")
    args = parser.parse_args()

    model = keras.models.load_model(args.model)
    env = LargeWarehouseEnv(layout_seed=336,
                            render_mode=None if args.no_render else "human")
    wins = 0
    for ep in range(args.episodes):
        wins += run_episode(model, env, seed=args.seed + ep,
                            pickup=args.pickup, drop=args.drop,
                            render=not args.no_render)
    print(f"Delivered {wins}/{args.episodes} episodes with the saved model.")
    env.close()


if __name__ == "__main__":
    main()
