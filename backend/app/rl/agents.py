"""Common agent interface.

Every agent the platform can run exposes the same surface:
select_action / predict / load_model / save_model / get_action_values /
get_metadata. Original assignment agents are wrapped, not modified.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np


class BaseAgent:
    name = "base"
    algorithm = "unknown"

    def get_action_values(self, state) -> np.ndarray:
        raise NotImplementedError

    def select_action(self, state, epsilon: float = 0.0) -> int:
        return int(np.argmax(self.get_action_values(state)))

    def predict(self, state) -> int:
        return self.select_action(state, epsilon=0.0)

    def load_model(self, path: str):
        raise NotImplementedError

    def save_model(self, path: str):
        raise NotImplementedError

    def get_metadata(self) -> dict:
        return {"name": self.name, "algorithm": self.algorithm}

    def inference_latency_ms(self, state, repeats: int = 50) -> float:
        start = time.perf_counter()
        for _ in range(repeats):
            self.get_action_values(state)
        return (time.perf_counter() - start) / repeats * 1000


class RandomAgent(BaseAgent):
    name = "Random"
    algorithm = "Uniform random baseline"

    def __init__(self, seed: int = 336):
        self.rng = np.random.default_rng(seed)

    def get_action_values(self, state):
        return np.zeros(4, dtype=np.float32)

    def select_action(self, state, epsilon: float = 0.0) -> int:
        return int(self.rng.integers(4))


class KerasModelAgent(BaseAgent):
    """Wraps a saved .keras model (original DQN / Double DQN checkpoints)."""

    def __init__(self, model_path: str, name: str, algorithm: str):
        import keras
        self.model_path = model_path
        self.name = name
        self.algorithm = algorithm
        self.model = keras.models.load_model(model_path)

    def get_action_values(self, state):
        return np.asarray(self.model(np.asarray(state)[None, :],
                                     training=False))[0]

    def load_model(self, path: str):
        import keras
        self.model = keras.models.load_model(path)
        self.model_path = path

    def save_model(self, path: str):
        self.model.save(path)

    def get_metadata(self) -> dict:
        return {"name": self.name, "algorithm": self.algorithm,
                "checkpoint": os.path.basename(self.model_path),
                "state_size": int(self.model.input_shape[-1]),
                "feature_version": "v1-enhanced-21",
                "parameters": int(self.model.count_params())}


class AdvancedAgentWrapper(BaseAgent):
    """Wraps AdvancedAgent (Dueling Double DQN + PER + N-step)."""

    def __init__(self, agent):
        self.agent = agent
        self.name = "Advanced (Dueling Double DQN + PER + N-step)"
        self.algorithm = "Dueling Double DQN + PER + N-step"

    def get_action_values(self, state):
        return self.agent.q_values(np.asarray(state, dtype=np.float32))

    def load_model(self, path: str):
        from .advanced import AdvancedAgent
        self.agent = AdvancedAgent.load(path)

    def save_model(self, path: str):
        self.agent.save(path)

    def get_metadata(self) -> dict:
        meta = self.agent.metadata()
        meta.update({"name": self.name, "algorithm": self.algorithm,
                     "parameters": int(self.agent.online.count_params())})
        return meta
