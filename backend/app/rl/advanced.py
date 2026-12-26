"""Advanced agent: Dueling Double DQN + Prioritized Replay + N-step returns.

Built incrementally on the original DQN (which stays as the baseline):
- Dueling architecture: separate value V(s) and advantage A(s, a) streams,
  combined as Q(s, a) = V(s) + A(s, a) - mean(A(s, :)).
- Prioritized Experience Replay: sum-tree sampling proportional to TD error,
  importance-sampling weights with beta annealing.
- N-step returns (default n=3) with correct episode-boundary handling.
- Gradient clipping, Double-DQN target, configurable target sync.

Weights are saved with `save_weights` + a JSON metadata sidecar, because the
dueling combination layer is custom; `load` rebuilds the architecture from
the metadata. This is also what makes full checkpoint/resume possible.
"""

from __future__ import annotations

import json
import os
import random
from collections import deque

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np


# --------------------------------------------------------------------------
# Prioritized replay (sum-tree)
# --------------------------------------------------------------------------
class SumTree:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float64)
        self.data = [None] * capacity
        self.size = 0
        self.write = 0

    def _propagate(self, idx, change):
        parent = idx // 2
        while parent >= 1:
            self.tree[parent] += change
            parent //= 2

    def add(self, priority: float, item):
        idx = self.write + self.capacity
        self.data[self.write] = item
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)
        self.write = (self.write + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def update(self, idx: int, priority: float):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, value: float):
        idx = 1
        while idx < self.capacity:
            left = 2 * idx
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = left + 1
        data_idx = idx - self.capacity
        return idx, self.tree[idx], self.data[data_idx]

    @property
    def total(self):
        return self.tree[1]


class PrioritizedReplay:
    def __init__(self, capacity: int = 50_000, alpha: float = 0.6,
                 beta_start: float = 0.4, epsilon: float = 1e-6):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.beta = beta_start
        self.epsilon = epsilon
        self.max_priority = 1.0

    def add(self, transition):
        self.tree.add(self.max_priority ** self.alpha, transition)

    def sample(self, batch_size: int, rng: random.Random):
        segment = self.tree.total / batch_size
        indices, priorities, batch = [], [], []
        for i in range(batch_size):
            value = rng.uniform(segment * i, segment * (i + 1))
            idx, priority, item = self.tree.get(value)
            indices.append(idx)
            priorities.append(priority)
            batch.append(item)
        probs = np.asarray(priorities) / self.tree.total
        weights = (self.tree.size * probs) ** (-self.beta)
        weights = (weights / weights.max()).astype(np.float32)
        return indices, weights, batch

    def update_priorities(self, indices, td_errors):
        for idx, td in zip(indices, td_errors):
            priority = (abs(float(td)) + self.epsilon) ** self.alpha
            self.max_priority = max(self.max_priority,
                                    abs(float(td)) + self.epsilon)
            self.tree.update(idx, priority)

    def __len__(self):
        return self.tree.size


# --------------------------------------------------------------------------
# Dueling network
# --------------------------------------------------------------------------
def build_dueling_network(state_size: int = 21, hidden: int = 128,
                          learning_rate: float = 7e-4,
                          clipnorm: float = 1.0) -> keras.Model:
    inputs = keras.layers.Input(shape=(state_size,), name="state")
    x = keras.layers.Dense(hidden, activation="relu", name="trunk_1")(inputs)
    x = keras.layers.Dense(hidden, activation="relu", name="trunk_2")(x)
    value = keras.layers.Dense(64, activation="relu", name="value_hidden")(x)
    value = keras.layers.Dense(1, name="value")(value)
    advantage = keras.layers.Dense(64, activation="relu",
                                   name="advantage_hidden")(x)
    advantage = keras.layers.Dense(4, name="advantage")(advantage)
    # Q(s, a) = V(s) + A(s, a) - mean(A(s, :))
    mean_adv = keras.layers.Lambda(
        lambda a: keras.ops.mean(a, axis=1, keepdims=True),
        name="mean_advantage")(advantage)
    centred = keras.layers.Subtract(name="centred_advantage")(
        [advantage, mean_adv])
    q_values = keras.layers.Add(name="q_values")([value, centred])
    model = keras.Model(inputs, q_values, name="dueling_double_dqn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate,
                                        clipnorm=clipnorm),
        loss=keras.losses.Huber())
    return model


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
class AdvancedAgent:
    """Dueling Double DQN + PER + n-step. Same act/learn shape as dqn.py."""

    name = "Dueling Double DQN + PER + N-step"

    def __init__(self, state_size: int = 21, seed: int = 336,
                 gamma: float = 0.97, n_step: int = 3, batch_size: int = 64,
                 buffer_capacity: int = 50_000, target_sync_steps: int = 500,
                 train_every: int = 4, warmup_steps: int = 1_000,
                 learning_rate: float = 7e-4):
        self.state_size = state_size
        self.seed = seed
        self.gamma = gamma
        self.n_step = n_step
        self.batch_size = batch_size
        self.target_sync_steps = target_sync_steps
        self.train_every = train_every
        self.warmup_steps = warmup_steps
        self.learning_rate = learning_rate
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        keras.utils.set_random_seed(seed)
        self.online = build_dueling_network(state_size,
                                            learning_rate=learning_rate)
        self.target = build_dueling_network(state_size,
                                            learning_rate=learning_rate)
        self.target.set_weights(self.online.get_weights())
        self.buffer = PrioritizedReplay(buffer_capacity)
        self._nstep = deque(maxlen=n_step)
        self.env_steps = 0
        self.episodes_done = 0
        self.losses = []

    # -- acting ------------------------------------------------------------
    def q_values(self, state: np.ndarray) -> np.ndarray:
        return np.asarray(self.online(state[None, :], training=False))[0]

    def act(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        if self.np_rng.random() < epsilon:
            return int(self.np_rng.integers(4))
        return int(np.argmax(self.q_values(state)))

    # -- n-step transition assembly ----------------------------------------
    def remember(self, state, action, reward, next_state, done):
        """Push one raw step; emits an n-step transition when the window is
        full, and flushes correctly at episode boundaries."""
        self._nstep.append((state, action, reward, next_state, done))
        if len(self._nstep) == self.n_step:
            self._emit()
        if done:
            while self._nstep:
                self._emit()

    def _emit(self):
        state, action = self._nstep[0][0], self._nstep[0][1]
        total, discount, next_state, done = 0.0, 1.0, None, False
        for _, _, reward, ns, d in self._nstep:
            total += discount * reward
            discount *= self.gamma
            next_state, done = ns, d
            if d:
                break
        self.buffer.add((state, action, total, next_state, done, discount))
        self._nstep.popleft()

    # -- learning ------------------------------------------------------------
    def learn(self, beta: float | None = None):
        if len(self.buffer) < max(self.batch_size, self.warmup_steps):
            return None
        if beta is not None:
            self.buffer.beta = beta
        indices, weights, batch = self.buffer.sample(self.batch_size,
                                                      self.rng)
        states, actions, rewards, next_states, dones, discounts = zip(*batch)
        states = np.asarray(states, dtype=np.float32)
        next_states = np.asarray(next_states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.int32)
        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32)
        discounts = np.asarray(discounts, dtype=np.float32)

        q_next_target = np.asarray(self.target(next_states, training=False))
        q_online = np.asarray(self.online(
            np.concatenate([states, next_states]), training=False))
        targets = q_online[:self.batch_size].copy()
        # Double DQN: online chooses, target values.
        best = np.argmax(q_online[self.batch_size:], axis=1)
        next_values = q_next_target[np.arange(self.batch_size), best]
        td_targets = rewards + discounts * next_values * (1.0 - dones)
        current = targets[np.arange(self.batch_size), actions]
        td_errors = td_targets - current
        targets[np.arange(self.batch_size), actions] = td_targets
        loss = self.online.train_on_batch(states, targets,
                                          sample_weight=weights)
        self.buffer.update_priorities(indices, td_errors)
        self.losses.append(float(loss))
        return float(loss)

    def maybe_sync_target(self):
        if self.env_steps % self.target_sync_steps == 0:
            self.target.set_weights(self.online.get_weights())

    # -- persistence ---------------------------------------------------------
    def metadata(self) -> dict:
        return {"agent": self.name, "state_size": self.state_size,
                "seed": self.seed, "gamma": self.gamma,
                "n_step": self.n_step, "batch_size": self.batch_size,
                "learning_rate": self.learning_rate,
                "env_steps": self.env_steps,
                "episodes_done": self.episodes_done,
                "feature_version": "v1-enhanced-21"}

    def save(self, weights_path: str):
        self.online.save_weights(weights_path)
        with open(weights_path + ".json", "w") as f:
            json.dump(self.metadata(), f, indent=2)

    @classmethod
    def load(cls, weights_path: str) -> "AdvancedAgent":
        with open(weights_path + ".json") as f:
            meta = json.load(f)
        agent = cls(state_size=meta["state_size"], seed=meta["seed"],
                    gamma=meta["gamma"], n_step=meta["n_step"],
                    batch_size=meta["batch_size"],
                    learning_rate=meta["learning_rate"])
        agent.online.optimizer.build(agent.online.trainable_variables)
        agent.online.load_weights(weights_path)
        agent.target.set_weights(agent.online.get_weights())
        agent.env_steps = meta.get("env_steps", 0)
        agent.episodes_done = meta.get("episodes_done", 0)
        return agent
