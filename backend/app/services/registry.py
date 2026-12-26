"""Model registry: every agent the platform can run, with measured metrics
read from the results files (never hardcoded in the frontend)."""

from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))


def _load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


class ModelRegistry:
    def __init__(self, root: str = ROOT):
        self.root = root
        self._agents = {}
        self.refresh()

    def refresh(self):
        """Reload measured metrics from the results files.

        Called explicitly by request handlers instead of re-running
        __init__, so cached agent instances survive a refresh.
        """
        self.results = _load_json(os.path.join(self.root, "results",
                                               "results.json"))
        self.advanced = _load_json(os.path.join(
            self.root, "results", "advanced_results.json"))

    def list_models(self) -> list[dict]:
        r, adv = self.results, self.advanced
        models = [
            {"id": "random", "name": "Random", "algorithm": "Uniform random",
             "warehouse": "both", "state_size": 0,
             "success_rate": (r.get("random_large") or {}).get("success_rate"),
             "mean_steps": (r.get("random_large") or {}).get("mean_steps")},
            {"id": "q-learning", "name": "Q-learning",
             "algorithm": "Tabular Q-learning", "warehouse": "small",
             "state_size": 3,
             "success_rate": ((r.get("q_learning") or {}).get(
                 "greedy_100") or {}).get("success_rate"),
             "mean_steps": ((r.get("q_learning") or {}).get(
                 "greedy_100") or {}).get("mean_steps"),
             "checkpoint": "models/q_table.npy"},
            {"id": "dqn-original", "name": "DQN (original, seed 338)",
             "algorithm": "DQN", "warehouse": "large", "state_size": 21,
             "success_rate": ((r.get("best_model") or {}).get(
                 "evaluation") or {}).get("success_rate"),
             "mean_steps": ((r.get("best_model") or {}).get(
                 "evaluation") or {}).get("mean_steps"),
             "checkpoint": "models/best_model.keras"},
            {"id": "double-dqn", "name": "Double DQN (seed 338)",
             "algorithm": "Double DQN", "warehouse": "large", "state_size": 21,
             "success_rate": (((r.get("Double DQN") or {}).get(
                 "per_seed") or {}).get("338") or {}).get("success_rate"),
             "mean_steps": (((r.get("Double DQN") or {}).get(
                 "per_seed") or {}).get("338") or {}).get("mean_steps"),
             "checkpoint": "models/checkpoints/double_dqn_seed338.keras"},
        ]
        adv_path = os.path.join(self.root, "models",
                                "advanced_agent.weights.h5")
        if os.path.exists(adv_path):
            suites = adv.get("suites") or {}
            test = (suites.get("test") or {}).get("advanced") or {}
            models.append({
                "id": "advanced",
                "name": "Advanced (Dueling Double DQN + PER + N-step)",
                "algorithm": "Dueling Double DQN + PER + N-step",
                "warehouse": "large", "state_size": 21,
                "success_rate": test.get("success_rate"),
                "mean_steps": test.get("mean_steps"),
                "checkpoint": "models/advanced_agent.weights.h5",
                "trained_with": "domain randomization",
            })
        return models

    def get_agent(self, model_id: str):
        if model_id in self._agents:
            return self._agents[model_id]
        from ..rl.agents import (AdvancedAgentWrapper, KerasModelAgent,
                                 RandomAgent)
        if model_id == "random":
            agent = RandomAgent()
        elif model_id == "dqn-original":
            agent = KerasModelAgent(
                os.path.join(self.root, "models", "best_model.keras"),
                "DQN (original, seed 338)", "DQN")
        elif model_id == "double-dqn":
            agent = KerasModelAgent(
                os.path.join(self.root, "models", "checkpoints",
                             "double_dqn_seed338.keras"),
                "Double DQN (seed 338)", "Double DQN")
        elif model_id == "advanced":
            from ..rl.advanced import AdvancedAgent
            agent = AdvancedAgentWrapper(AdvancedAgent.load(
                os.path.join(self.root, "models",
                             "advanced_agent.weights.h5")))
        elif model_id == "q-learning":
            agent = _QLearningAgent(os.path.join(self.root, "models",
                                                 "q_table.npy"))
        else:
            raise KeyError(f"unknown model {model_id!r}")
        self._agents[model_id] = agent
        return agent


class _QLearningAgent:
    """Q-table agent for the small warehouse (state = x, y, carrying)."""

    name = "Q-learning"
    algorithm = "Tabular Q-learning"

    def __init__(self, path):
        import numpy as np
        self.Q = np.load(path)

    def get_action_values(self, state):
        # state here is the small-env observation [x, y, carrying]
        x, y, carrying = int(state[0]), int(state[1]), int(state[2])
        return self.Q[x, y, carrying]

    def select_action(self, state, epsilon=0.0):
        import numpy as np
        return int(np.argmax(self.get_action_values(state)))

    def get_metadata(self):
        return {"name": self.name, "algorithm": self.algorithm,
                "state_size": 3, "checkpoint": "models/q_table.npy"}
