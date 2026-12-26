"""Training runner: domain-randomized advanced-agent training with
resumable checkpoints and experiment tracking.

Checkpoint = a directory containing:
  online.weights.h5 / target.weights.h5   network weights
  state.json   counters, epsilon, config, feature version, run id
  replay.pkl   prioritized-replay contents (transitions + priorities)
Resume restores all of it, so an interrupted run continues where it stopped.
"""

from __future__ import annotations

import json
import os
import pickle
import random
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from warehouse_env import enhanced_features

from ..rl.advanced import AdvancedAgent
from ..rl.domain import (TRAIN_LAYOUT_SEEDS, evaluate_on_suite,
                         make_random_env, random_start_options)


@dataclass
class TrainConfig:
    seed: int = 336
    episodes: int = 3000
    gamma: float = 0.97
    n_step: int = 3
    batch_size: int = 64
    buffer_capacity: int = 50_000
    learning_rate: float = 7e-4
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int = 2000
    domain_randomization: bool = True
    feature_version: str = "v1-enhanced-21"
    checkpoint_every_episodes: int = 500
    validate_every_episodes: int = 500  # 0 disables best-model selection

    def to_dict(self):
        return asdict(self)


class TrainingJob:
    """One training run, controllable from the API (pause/resume/cancel)."""

    def __init__(self, config: TrainConfig, checkpoint_dir: str,
                 store=None, run_id: str | None = None):
        self.config = config
        self.checkpoint_dir = checkpoint_dir
        self.store = store
        self.run_id = run_id
        self.status = "created"      # created|running|paused|completed|cancelled|failed
        self.history = {"returns": [], "lengths": [], "successes": [],
                        "collisions": [], "losses": []}
        self.agent: AdvancedAgent | None = None
        self.error: str | None = None
        self._pause = threading.Event()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self.started_at: float | None = None
        self.best_validation: float | None = None
        self.best_episode: int | None = None

    # -- control -------------------------------------------------------------
    def start(self, resume: bool = False):
        if self._thread and self._thread.is_alive():
            raise RuntimeError("training job already running")
        self._cancel.clear()
        self._pause.clear()
        self._thread = threading.Thread(target=self._run, args=(resume,),
                                        daemon=True)
        self._thread.start()

    def pause(self):
        self._pause.set()
        self.status = "paused"

    def resume(self):
        self._pause.clear()
        if self.status == "paused":
            self.status = "running"

    def cancel(self):
        self._cancel.set()
        self._pause.clear()

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    def progress(self) -> dict:
        agent = self.agent
        recent = self.history["successes"][-200:]
        return {
            "run_id": self.run_id, "status": self.status,
            "episode": agent.episodes_done if agent else 0,
            "total_episodes": self.config.episodes,
            "env_steps": agent.env_steps if agent else 0,
            "epsilon": self._epsilon(agent.episodes_done) if agent else None,
            "recent_success_rate": float(np.mean(recent)) if recent else None,
            "recent_mean_return": float(np.mean(
                self.history["returns"][-200:])) if self.history["returns"]
            else None,
            "replay_size": len(agent.buffer) if agent else 0,
            "replay_capacity": self.config.buffer_capacity,
            "error": self.error,
            "best_validation": self.best_validation,
            "best_episode": self.best_episode,
        }

    def _epsilon(self, episode: int) -> float:
        frac = min(1.0, episode / max(1, self.config.epsilon_decay_episodes))
        return self.config.epsilon_start + frac * (
            self.config.epsilon_end - self.config.epsilon_start)

    # -- checkpointing ---------------------------------------------------------
    def save_checkpoint(self):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        agent = self.agent
        agent.online.save_weights(
            os.path.join(self.checkpoint_dir, "online.weights.h5"))
        agent.target.save_weights(
            os.path.join(self.checkpoint_dir, "target.weights.h5"))
        state = {"config": self.config.to_dict(), "run_id": self.run_id,
                 "episodes_done": agent.episodes_done,
                 "env_steps": agent.env_steps,
                 "epsilon": self._epsilon(agent.episodes_done),
                 "history": self.history,
                 "buffer_beta": agent.buffer.beta,
                 "buffer_max_priority": agent.buffer.max_priority}
        with open(os.path.join(self.checkpoint_dir, "state.json"), "w") as f:
            json.dump(state, f)
        # Optimizer state, so resume continues Adam exactly where it stopped.
        with open(os.path.join(self.checkpoint_dir, "optimizer.pkl"),
                  "wb") as f:
            pickle.dump([v.numpy() for v in
                         agent.online.optimizer.variables], f)
        replay = {"data": agent.buffer.tree.data,
                  "tree": agent.buffer.tree.tree,
                  "size": agent.buffer.tree.size,
                  "write": agent.buffer.tree.write}
        with open(os.path.join(self.checkpoint_dir, "replay.pkl"), "wb") as f:
            pickle.dump(replay, f)

    def load_checkpoint(self):
        with open(os.path.join(self.checkpoint_dir, "state.json")) as f:
            state = json.load(f)
        agent = self._make_agent()
        agent.online.load_weights(
            os.path.join(self.checkpoint_dir, "online.weights.h5"))
        agent.target.load_weights(
            os.path.join(self.checkpoint_dir, "target.weights.h5"))
        opt_path = os.path.join(self.checkpoint_dir, "optimizer.pkl")
        if os.path.exists(opt_path):
            with open(opt_path, "rb") as f:
                opt_values = pickle.load(f)
            agent.online.optimizer.build(agent.online.trainable_variables)
            for var, value in zip(agent.online.optimizer.variables,
                                  opt_values):
                var.assign(value)
        agent.episodes_done = state["episodes_done"]
        agent.env_steps = state["env_steps"]
        agent.buffer.beta = state.get("buffer_beta", 0.4)
        agent.buffer.max_priority = state.get("buffer_max_priority", 1.0)
        with open(os.path.join(self.checkpoint_dir, "replay.pkl"), "rb") as f:
            replay = pickle.load(f)
        agent.buffer.tree.data = replay["data"]
        agent.buffer.tree.tree = replay["tree"]
        agent.buffer.tree.size = replay["size"]
        agent.buffer.tree.write = replay["write"]
        self.history = state["history"]
        self.agent = agent
        return state

    def _make_agent(self) -> AdvancedAgent:
        c = self.config
        return AdvancedAgent(seed=c.seed, gamma=c.gamma, n_step=c.n_step,
                             batch_size=c.batch_size,
                             buffer_capacity=c.buffer_capacity,
                             learning_rate=c.learning_rate)

    def _maybe_update_best(self):
        """Validation-based best-model selection: keep the weights with the
        best validation-suite success, never blindly the last checkpoint.
        The final test suite is never used for selection."""
        if not self.config.validate_every_episodes:
            return
        agent = self.agent
        result = evaluate_on_suite(lambda s, e: agent.act(s, 0.0),
                                   "validation", enhanced_features,
                                   episodes_per_layout=5)
        score = result["success_rate"]
        self.history.setdefault("validation", []).append(
            {"episode": agent.episodes_done, "success_rate": score})
        if self.best_validation is None or score > self.best_validation:
            self.best_validation = score
            self.best_episode = agent.episodes_done
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            agent.online.save_weights(os.path.join(
                self.checkpoint_dir, "best.weights.h5"))
            with open(os.path.join(self.checkpoint_dir, "best.json"),
                      "w") as f:
                json.dump({"episode": self.best_episode,
                           "validation_success": score}, f)

    def _restore_best(self):
        best = os.path.join(self.checkpoint_dir, "best.weights.h5")
        if self.config.validate_every_episodes and os.path.exists(best):
            self.agent.online.load_weights(best)
            self.agent.target.set_weights(self.agent.online.get_weights())

    # -- main loop -------------------------------------------------------------
    def _run(self, resume: bool):
        self.status = "running"
        self.started_at = time.time()
        try:
            if resume and os.path.exists(
                    os.path.join(self.checkpoint_dir, "state.json")):
                self.load_checkpoint()
            else:
                self.agent = self._make_agent()
            agent = self.agent
            rng = np.random.default_rng(self.config.seed + 777)
            layout_seeds = list(TRAIN_LAYOUT_SEEDS)
            while agent.episodes_done < self.config.episodes:
                if self._cancel.is_set():
                    self.status = "cancelled"
                    self.save_checkpoint()
                    return
                while self._pause.is_set() and not self._cancel.is_set():
                    time.sleep(0.1)
                ep = agent.episodes_done
                epsilon = self._epsilon(ep)
                beta = 0.4 + 0.6 * min(1.0, ep / self.config.episodes)
                if self.config.domain_randomization:
                    layout_seed = layout_seeds[int(rng.integers(
                        len(layout_seeds)))]
                    env = make_random_env(rng, layout_seed=layout_seed)
                    options = random_start_options(env, rng)
                else:
                    from warehouse_env import LargeWarehouseEnv
                    env = LargeWarehouseEnv(layout_seed=336)
                    options = None
                obs, _ = env.reset(
                    seed=self.config.seed * 100_000 + ep, options=options)
                state = enhanced_features(obs, env)
                total, done = 0.0, False
                while not done:
                    action = agent.act(state, epsilon)
                    obs, reward, terminated, truncated, info = env.step(action)
                    next_state = enhanced_features(obs, env)
                    agent.remember(state, action, reward, next_state,
                                   terminated)
                    agent.env_steps += 1
                    if agent.env_steps % agent.train_every == 0:
                        agent.learn(beta=beta)
                    agent.maybe_sync_target()
                    state = next_state
                    total += reward
                    done = terminated or truncated
                agent.episodes_done += 1
                self.history["returns"].append(total)
                self.history["lengths"].append(info["steps"])
                self.history["successes"].append(float(info["delivered"]))
                self.history["collisions"].append(info["collisions"])
                if agent.losses:
                    self.history["losses"].append(
                        float(np.mean(agent.losses[-50:])))
                if agent.episodes_done % \
                        self.config.checkpoint_every_episodes == 0:
                    self.save_checkpoint()
                    self._maybe_update_best()
            self.save_checkpoint()
            if self.config.validate_every_episodes and (
                    agent.episodes_done
                    % self.config.validate_every_episodes == 0
                    or self.best_validation is not None):
                self._maybe_update_best()
            self._restore_best()
            self.status = "completed"
            if self.store and self.run_id:
                evaluation = evaluate_on_suite(
                    lambda s, e: agent.act(s, 0.0), "validation",
                    enhanced_features)
                self.store.finish_run(
                    self.run_id,
                    metrics={"final_recent_success": float(np.mean(
                        self.history["successes"][-200:]))},
                    evaluation=evaluation,
                    artifact=self.checkpoint_dir,
                    duration_s=time.time() - self.started_at)
        except Exception as exc:  # surfaced via progress(), never swallowed
            self.status = "failed"
            self.error = f"{type(exc).__name__}: {exc}"
            if self.store and self.run_id:
                self.store.finish_run(self.run_id, {}, {}, None,
                                      time.time() - (self.started_at or 0),
                                      status="failed")
