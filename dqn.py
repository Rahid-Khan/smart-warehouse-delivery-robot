"""
Stage 3 - Deep Q-Network (DQN) and Double DQN on the large 10x10 warehouse.

Both agents share everything except the target calculation, so the comparison
is fair (same network, replay buffer, exploration, seeds and episode count):

* DQN        : target = r + gamma * max_a' Q_target(s', a')
* Double DQN : target = r + gamma * Q_target(s', argmax_a' Q_online(s', a'))

Plain DQN uses the same network to *choose* and to *value* the best next
action, which systematically overestimates Q-values. Double DQN separates the
two jobs (online net chooses, target net values), reducing that bias.

Key ingredients required by the brief:
* experience replay buffer (breaks the correlation between consecutive steps),
* a separate target network, copied from the online network every N steps
  (stops the target moving at every gradient step),
* all inputs scaled to a similar range (see warehouse_env.base_features /
  enhanced_features).
"""

from __future__ import annotations

import os
import random
from collections import deque

# Keras 3 runs on TensorFlow by default. On a machine without TensorFlow the
# same code runs on the JAX backend with KERAS_BACKEND=jax; the saved .keras
# model loads under either backend.
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np

from warehouse_env import LargeWarehouseEnv, base_features, enhanced_features


def build_network(state_size: int, learning_rate: float = 1e-3) -> keras.Model:
    """MLP: state -> 128 -> 128 -> 4 Q-values (one per action)."""
    model = keras.Sequential([
        keras.layers.Input(shape=(state_size,), name="state"),
        keras.layers.Dense(128, activation="relu", name="hidden_1"),
        keras.layers.Dense(128, activation="relu", name="hidden_2"),
        keras.layers.Dense(4, name="q_values"),   # linear output: Q can be < 0
    ], name="warehouse_dqn")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=keras.losses.Huber())     # Huber: robust to big TD errors
    return model


class ReplayBuffer:
    """Fixed-size ring buffer of (state, action, reward, next_state, done)."""

    def __init__(self, capacity: int = 50_000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int, rng: random.Random):
        batch = rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.asarray(states, dtype=np.float32),
                np.asarray(actions, dtype=np.int32),
                np.asarray(rewards, dtype=np.float32),
                np.asarray(next_states, dtype=np.float32),
                np.asarray(dones, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, state_size: int, double: bool = False, seed: int = 336,
                 gamma: float = 0.97, batch_size: int = 64,
                 learning_rate: float = 1e-3,
                 buffer_capacity: int = 50_000, target_sync_steps: int = 500,
                 train_every: int = 4, warmup_steps: int = 1_000):
        self.double = double
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync_steps = target_sync_steps
        self.train_every = train_every
        self.warmup_steps = warmup_steps
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        keras.utils.set_random_seed(seed)

        self.online = build_network(state_size, learning_rate)
        self.target = build_network(state_size, learning_rate)
        self.target.set_weights(self.online.get_weights())
        self.buffer = ReplayBuffer(buffer_capacity)
        self.env_steps = 0
        self.losses = []

    def q_values(self, state: np.ndarray) -> np.ndarray:
        return np.asarray(self.online(state[None, :], training=False))[0]

    def act(self, state: np.ndarray, epsilon: float) -> int:
        if self.np_rng.random() < epsilon:
            return int(self.np_rng.integers(4))
        return int(np.argmax(self.q_values(state)))

    def remember(self, state, action, reward, next_state, done):
        self.buffer.add(state, action, reward, next_state, done)

    def learn(self):
        """One gradient step on a random replay batch (the heart of DQN)."""
        if len(self.buffer) < max(self.batch_size, self.warmup_steps):
            return None
        states, actions, rewards, next_states, dones = \
            self.buffer.sample(self.batch_size, self.rng)

        q_next_target = np.asarray(self.target(next_states, training=False))
        # One combined forward pass for current and next states.
        q_online = np.asarray(self.online(
            np.concatenate([states, next_states]), training=False))
        targets = q_online[:self.batch_size].copy()
        if self.double:
            # Online net chooses the best next action, target net values it.
            best_actions = np.argmax(q_online[self.batch_size:], axis=1)
            next_values = q_next_target[np.arange(self.batch_size), best_actions]
        else:
            next_values = np.max(q_next_target, axis=1)
        td_targets = rewards + self.gamma * next_values * (1.0 - dones)
        targets[np.arange(self.batch_size), actions] = td_targets
        loss = self.online.train_on_batch(states, targets)
        self.losses.append(float(loss))
        return float(loss)

    def maybe_sync_target(self):
        if self.env_steps % self.target_sync_steps == 0:
            self.target.set_weights(self.online.get_weights())


def make_feature_fn(kind: str):
    """'base' = brief's 8 scaled values; 'enhanced' = 21 values (see env file)."""
    if kind == "base":
        return lambda obs, env: base_features(obs, env.width), 8
    if kind == "enhanced":
        return lambda obs, env: enhanced_features(obs, env), 21
    raise ValueError(kind)


# Curriculum (brief, Stage 3: "train on smaller grids first"): the first 20%
# of episodes run on a 6x6 warehouse with the large-warehouse rules (random
# pickup/drop, battery, charger), the next 20% on 8x8, the rest on the real
# 10x10. Shorter trips mean the +10/+20 rewards are reached far more often
# early on, so the network learns "head for the target" before facing the
# full-size problem. Coordinates are scaled by grid size, so the same network
# transfers between phases.
CURRICULUM = [(6, 5, 0.20), (8, 10, 0.20), (10, 15, 0.60)]


def train_dqn(double: bool, seed: int, episodes: int = 3000,
              feature_kind: str = "enhanced", pickup_reward: float = 10.0,
              epsilon_start: float = 1.0, epsilon_end: float = 0.05,
              epsilon_decay_episodes: int = 2000, log_every: int = 250,
              label: str = "", curriculum: bool = True):
    """Train one agent. Returns (agent, history) with per-episode metrics."""
    feature_fn, state_size = make_feature_fn(feature_kind)
    phases = CURRICULUM if curriculum else [(10, 15, 1.0)]
    envs = {size: LargeWarehouseEnv(layout_seed=336, pickup_reward=pickup_reward,
                                    width=size, height=size, n_shelves=shelves)
            for size, shelves, _ in phases}
    agent = DQNAgent(state_size, double=double, seed=seed)

    def env_for_episode(ep: int):
        done = 0
        for size, _, fraction in phases:
            done += round(fraction * episodes)
            if ep < done:
                return envs[size]
        return envs[phases[-1][0]]

    history = {"returns": [], "lengths": [], "successes": [], "collisions": [],
               "grid_sizes": []}
    for ep in range(episodes):
        env = env_for_episode(ep)
        # Linear epsilon decay: explore early, exploit late.
        frac = min(1.0, ep / max(1, epsilon_decay_episodes))
        epsilon = epsilon_start + frac * (epsilon_end - epsilon_start)

        obs, _ = env.reset(seed=seed * 100_000 + ep)
        state = feature_fn(obs, env)
        total, done = 0.0, False
        while not done:
            action = agent.act(state, epsilon)
            obs, reward, terminated, truncated, info = env.step(action)
            next_state = feature_fn(obs, env)
            agent.remember(state, action, reward, next_state, terminated)
            agent.env_steps += 1
            if agent.env_steps % agent.train_every == 0:
                agent.learn()
            agent.maybe_sync_target()
            state = next_state
            total += reward
            done = terminated or truncated

        history["returns"].append(total)
        history["lengths"].append(info["steps"])
        history["successes"].append(float(info["delivered"]))
        history["collisions"].append(info["collisions"])
        history["grid_sizes"].append(env.width)
        if log_every and (ep + 1) % log_every == 0:
            recent = slice(-log_every, None)
            print(f"[{label}] episode {ep + 1}/{episodes} grid={env.width}x{env.width} "
                  f"eps={epsilon:.2f} success={np.mean(history['successes'][recent]):.1%} "
                  f"return={np.mean(history['returns'][recent]):.1f} "
                  f"steps={np.mean(history['lengths'][recent]):.1f}", flush=True)
    return agent, history


def evaluate_agent(agent: DQNAgent, episodes: int = 200, seed: int = 50_000,
                   feature_kind: str = "enhanced", extra_shelves: int = 0,
                   pickup_reward: float = 10.0):
    """Greedy evaluation (epsilon = 0) on fresh episode seeds never trained on."""
    feature_fn, _ = make_feature_fn(feature_kind)
    env = LargeWarehouseEnv(layout_seed=336, extra_shelves=extra_shelves,
                            pickup_reward=pickup_reward)
    successes, steps, collisions, returns = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        state = feature_fn(obs, env)
        total, done = 0.0, False
        while not done:
            action = agent.act(state, epsilon=0.0)
            obs, reward, terminated, truncated, info = env.step(action)
            state = feature_fn(obs, env)
            total += reward
            done = terminated or truncated
        successes.append(float(info["delivered"]))
        steps.append(info["steps"])
        collisions.append(info["collisions"])
        returns.append(total)
    return {
        "success_rate": float(np.mean(successes)),
        "mean_steps": float(np.mean(steps)),
        "mean_collisions": float(np.mean(collisions)),
        "mean_return": float(np.mean(returns)),
        "episodes": episodes,
    }


def evaluate_random(episodes: int = 200, seed: int = 50_000, large: bool = True):
    """Random-agent baseline for the results table."""
    from warehouse_env import SmallWarehouseEnv
    env = LargeWarehouseEnv(layout_seed=336) if large else \
        SmallWarehouseEnv(layout_seed=336)
    rng = np.random.default_rng(seed)
    successes, steps, collisions = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            obs, reward, terminated, truncated, info = \
                env.step(int(rng.integers(4)))
            done = terminated or truncated
        successes.append(float(info["delivered"]))
        steps.append(info["steps"])
        collisions.append(info["collisions"])
    return {"success_rate": float(np.mean(successes)),
            "mean_steps": float(np.mean(steps)),
            "mean_collisions": float(np.mean(collisions)),
            "episodes": episodes}
