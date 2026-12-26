"""
Stage 2 - Tabular Q-learning on the small 6x6 warehouse (own implementation).

State  = (robot x, robot y, carrying)  ->  6 * 6 * 2 = 72 states.
Action = up / down / left / right      ->  Q-table shape (6, 6, 2, 4) = 288 values.

Update rule (Bellman / Q-learning):
    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s, a) ]
The max over next actions makes Q-learning off-policy: it learns the value of
the greedy policy while behaving epsilon-greedily for exploration.
"""

from __future__ import annotations

import numpy as np

from warehouse_env import SmallWarehouseEnv


def train_q_learning(episodes: int = 8000, seed: int = 336,
                     alpha: float = 0.1, gamma: float = 0.99,
                     epsilon_start: float = 1.0, epsilon_end: float = 0.05,
                     epsilon_decay: float = 0.9995):
    """Train tabular Q-learning. Returns (Q-table, per-episode history dict)."""
    rng = np.random.default_rng(seed)
    env = SmallWarehouseEnv(layout_seed=336)
    Q = np.zeros((6, 6, 2, 4), dtype=np.float64)

    returns, lengths, successes, collisions = [], [], [], []
    epsilon = epsilon_start
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        x, y, carrying = int(obs[0]), int(obs[1]), int(obs[2])
        total, done, delivered, hits = 0.0, False, False, 0
        while not done:
            if rng.random() < epsilon:
                action = int(rng.integers(4))          # explore
            else:
                action = int(np.argmax(Q[x, y, carrying]))  # exploit
            obs, reward, terminated, truncated, info = env.step(action)
            nx, ny, ncarrying = int(obs[0]), int(obs[1]), int(obs[2])
            # Terminal states have no future value.
            target = reward if terminated else \
                reward + gamma * np.max(Q[nx, ny, ncarrying])
            Q[x, y, carrying, action] += \
                alpha * (target - Q[x, y, carrying, action])
            x, y, carrying = nx, ny, ncarrying
            total += reward
            hits = info["collisions"]
            delivered = info["delivered"]
            done = terminated or truncated
        returns.append(total)
        lengths.append(info["steps"])
        successes.append(float(delivered))
        collisions.append(hits)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    history = {"returns": returns, "lengths": lengths,
               "successes": successes, "collisions": collisions}
    return Q, history


def greedy_episode(Q: np.ndarray, env: SmallWarehouseEnv, seed: int = 0,
                   options: dict | None = None):
    """Run one greedy (epsilon = 0) episode. Returns a result dict."""
    obs, _ = env.reset(seed=seed, options=options)
    total, done = 0.0, False
    while not done:
        x, y, carrying = int(obs[0]), int(obs[1]), int(obs[2])
        action = int(np.argmax(Q[x, y, carrying]))
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
    return {"delivered": info["delivered"], "steps": info["steps"],
            "collisions": info["collisions"], "return": total}


def evaluate_q(Q: np.ndarray, episodes: int = 100, seed: int = 10_000):
    """Success rate over `episodes` greedy episodes, as the brief requires.

    Note: the small warehouse is fully deterministic (fixed start, pickup and
    drop), so every greedy episode is identical. We therefore also report a
    harder robustness check with a random robot start cell in each episode.
    """
    env = SmallWarehouseEnv(layout_seed=336)
    results = [greedy_episode(Q, env, seed=seed + i) for i in range(episodes)]

    rng = np.random.default_rng(seed)
    free = [c for c in env.free_cells()
            if c not in (env.fixed_pickup, env.fixed_drop)]
    robust = [greedy_episode(Q, env, seed=seed + i,
                             options={"robot": free[int(rng.integers(len(free)))]})
              for i in range(episodes)]

    def summarise(rs):
        return {
            "success_rate": float(np.mean([r["delivered"] for r in rs])),
            "mean_steps": float(np.mean([r["steps"] for r in rs])),
            "mean_collisions": float(np.mean([r["collisions"] for r in rs])),
            "mean_return": float(np.mean([r["return"] for r in rs])),
        }

    return {"greedy_100": summarise(results),
            "random_start_100": summarise(robust)}


if __name__ == "__main__":
    Q, history = train_q_learning()
    print("Q-table shape:", Q.shape, "=", Q.size, "values")
    print("Last 500 training episodes: success "
          f"{np.mean(history['successes'][-500:]):.1%}, "
          f"mean return {np.mean(history['returns'][-500:]):.1f}")
    print(evaluate_q(Q))
