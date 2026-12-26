"""Domain randomization and scenario suites.

The original agent trained on one fixed shelf layout and lost ~36 points of
success when 3 shelves were added. The fix is to train and evaluate across
many valid layouts. Every generated layout passes the same BFS connectivity
guarantee as the original environment, and every scenario is reproducible
from its seed.

Scenario separation (never select a model on the final test set):
- training layouts:   seeds 1000-1099 (sampled during training)
- validation layouts: seeds 8000-8019 (model/early-stopping decisions)
- final test layouts: seeds 9000-9019 (reported once, unseen in training)
"""

from __future__ import annotations

import numpy as np

from warehouse_env import LargeWarehouseEnv

TRAIN_LAYOUT_SEEDS = range(1000, 1100)
VALIDATION_LAYOUT_SEEDS = range(8000, 8020)
TEST_LAYOUT_SEEDS = range(9000, 9020)


def make_random_env(rng: np.random.Generator, layout_seed: int | None = None,
                    size: int = 10, shelf_range=(12, 18)) -> LargeWarehouseEnv:
    """A large-rules warehouse with a randomized valid shelf layout."""
    if layout_seed is None:
        layout_seed = int(rng.integers(0, 1_000_000))
    n_shelves = int(rng.integers(shelf_range[0], shelf_range[1] + 1))
    return LargeWarehouseEnv(layout_seed=layout_seed, width=size, height=size,
                             n_shelves=n_shelves)


def random_start_options(env: LargeWarehouseEnv,
                         rng: np.random.Generator,
                         battery_range=(0.7, 1.0)) -> dict:
    """Random robot start + battery for one episode (pickup/drop are already
    randomized by the environment itself)."""
    free = [c for c in env.free_cells() if c != env.charger_cell]
    robot = free[int(rng.integers(len(free)))]
    battery = float(rng.uniform(*battery_range))
    # Round to whole 0.02 steps so the battery model stays exact.
    battery = max(0.02, round(battery / 0.02) * 0.02)
    return {"robot": robot, "battery": round(battery, 2)}


def scenario_suite(kind: str, episodes_per_layout: int = 10):
    """Deterministic (layout_seed, episode_seed) pairs for evaluation.

    kind: 'validation' | 'test' | 'original' (seed-336 layout, eval seeds).
    The same pairs are used for every agent, so comparisons are identical-
    scenario comparisons.
    """
    if kind == "original":
        return [(336, 50_000 + i) for i in range(200)]
    seeds = {"validation": VALIDATION_LAYOUT_SEEDS,
             "test": TEST_LAYOUT_SEEDS}[kind]
    return [(layout, 60_000 + layout * 100 + i)
            for layout in seeds for i in range(episodes_per_layout)]


def evaluate_on_suite(act_fn, kind: str, feature_fn,
                      episodes_per_layout: int = 10,
                      random_starts: bool = False) -> dict:
    """Greedy evaluation of `act_fn(state, env) -> action` on a suite."""
    successes, steps, collisions, returns, batteries = [], [], [], [], []
    envs = {}
    for layout_seed, ep_seed in scenario_suite(kind, episodes_per_layout):
        if layout_seed not in envs:
            envs[layout_seed] = LargeWarehouseEnv(layout_seed=layout_seed)
        env = envs[layout_seed]
        options = None
        if random_starts:
            rng = np.random.default_rng(ep_seed)
            options = random_start_options(env, rng)
            # Pickup/drop must differ from the random start; the env samples
            # them excluding the robot cell it is given.
        obs, _ = env.reset(seed=ep_seed, options=options)
        total, done = 0.0, False
        while not done:
            action = act_fn(feature_fn(obs, env), env)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        successes.append(float(info["delivered"]))
        steps.append(info["steps"])
        collisions.append(info["collisions"])
        returns.append(total)
        batteries.append(info["battery"])
    n = len(successes)
    p = float(np.mean(successes))
    # Wilson 95% confidence interval for the success proportion.
    z = 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {
        "suite": kind, "episodes": n,
        "success_rate": p,
        "success_ci95": [max(0.0, centre - half), min(1.0, centre + half)],
        "mean_steps": float(np.mean(steps)),
        "mean_collisions": float(np.mean(collisions)),
        "mean_return": float(np.mean(returns)),
        "mean_battery_remaining": float(np.mean(batteries)),
    }
