"""Simulation sessions: one Gymnasium env + one agent, stepped by the API.
The frontend only renders snapshots returned from here."""

from __future__ import annotations

import uuid

import numpy as np

from warehouse_env import (ACTION_NAMES, LargeWarehouseEnv, SmallWarehouseEnv,
                           enhanced_features)

from ..rl.planners import DELTAS, SafetyLayer, bfs_path, delivery_plan


class SimulationSession:
    def __init__(self, registry, model_id: str = "dqn-original",
                 warehouse: str = "large", layout_seed: int = 336,
                 size: int = 10, n_shelves: int = 15,
                 safety: bool = False):
        self.id = uuid.uuid4().hex[:12]
        self.registry = registry
        self.model_id = model_id
        self.warehouse = warehouse
        self.layout_seed = layout_seed
        self.safety_enabled = safety
        self.safety = SafetyLayer()
        if warehouse == "small":
            self.env = SmallWarehouseEnv(layout_seed=layout_seed)
        else:
            self.env = LargeWarehouseEnv(layout_seed=layout_seed, width=size,
                                         height=size, n_shelves=n_shelves)
        self.agent = registry.get_agent(model_id)
        self.obs = None
        self.info = {}
        self.total_reward = 0.0
        self.done = False
        self.last_action = None
        self.last_event = "created"
        self.executed_path = []
        self.playing = False
        self.reset()

    def _state_for_agent(self):
        if self.warehouse == "small":
            return self.obs
        return enhanced_features(self.obs, self.env)

    def reset(self, seed: int | None = None, options: dict | None = None):
        opts = {}
        if options:
            for key in ("robot", "pickup", "drop"):
                if options.get(key) is not None:
                    opts[key] = tuple(options[key])
            if options.get("battery") is not None:
                opts["battery"] = float(options["battery"])
            if options.get("carrying") is not None:
                opts["carrying"] = bool(options["carrying"])
        self.obs, self.info = self.env.reset(seed=seed, options=opts or None)
        self.total_reward = 0.0
        self.done = False
        self.last_action = None
        self.last_event = "reset"
        self.executed_path = [list(self.env.robot)]
        self.safety.reset()
        self.safety.observe(self.env.robot)
        return self.snapshot()

    def step(self):
        if self.done:
            return self.snapshot()
        state = self._state_for_agent()
        q_values = self.agent.get_action_values(state)
        action = int(np.argmax(q_values))
        intervened = False
        if self.safety_enabled and self.warehouse == "large":
            action, intervened = self.safety.safe_action(
                self.env, self.env.robot, action, q_values)
            # Assisted accuracy: recover from loops and rescue a battery
            # that cannot finish the delivery. Interventions are counted
            # and reported, never hidden as pure RL performance.
            env = self.env
            target = env.drop if env.carrying else env.pickup
            feas = self.safety.battery_feasible(
                env, env.robot, env.pickup, env.drop, env.carrying,
                env.battery)
            goal = None
            if (not feas["can_complete_delivery"]
                    and feas["can_reach_charger"]
                    and env.robot != env.charger_cell):
                goal = env.charger_cell
            elif self.safety.in_loop():
                goal = target
            if goal is not None:
                path = bfs_path(env, env.robot, goal)
                if path and len(path) > 1:
                    nxt = path[1]
                    delta = (nxt[0] - env.robot[0], nxt[1] - env.robot[1])
                    if delta in DELTAS:
                        action = DELTAS.index(delta)
                        intervened = True
                        self.safety.interventions += 1
        self.obs, reward, terminated, truncated, self.info = \
            self.env.step(action)
        self.total_reward += reward
        self.done = terminated or truncated
        self.last_action = action
        self.last_event = self.info["event"]
        self.executed_path.append(list(self.env.robot))
        self.safety.observe(self.env.robot)
        snap = self.snapshot()
        snap["safety_intervened"] = intervened
        return snap

    def snapshot(self) -> dict:
        env = self.env
        state = self._state_for_agent()
        try:
            q_values = [float(v) for v in self.agent.get_action_values(state)]
        except Exception:
            q_values = [0.0, 0.0, 0.0, 0.0]
        planned = None
        if self.warehouse == "large":
            cells, _ = delivery_plan(
                env, env.robot,
                env.robot if env.carrying else env.pickup, env.drop) \
                if env.carrying else delivery_plan(
                    env, env.robot, env.pickup, env.drop)
            planned = [list(c) for c in cells] if cells else None
            battery_info = self.safety.battery_feasible(
                env, env.robot, env.pickup, env.drop, env.carrying,
                env.battery)
        else:
            battery_info = None
        return {
            "id": self.id, "model_id": self.model_id,
            "warehouse": self.warehouse, "layout_seed": self.layout_seed,
            "width": env.width, "height": env.height,
            "shelves": [list(s) for s in sorted(env.shelves)],
            "robot": list(env.robot), "pickup": list(env.pickup),
            "drop": list(env.drop),
            "charger": list(env.charger_cell) if env.charger_cell else None,
            "carrying": env.carrying,
            "battery": env.battery if self.warehouse == "large" else None,
            "steps": self.info.get("steps", 0),
            "collisions": self.info.get("collisions", 0),
            "total_reward": self.total_reward,
            "done": self.done,
            "delivered": self.info.get("delivered", False),
            "event": self.last_event,
            "last_action": (ACTION_NAMES[self.last_action]
                            if self.last_action is not None else None),
            "q_values": q_values,
            "action_names": ACTION_NAMES,
            "planned_path": planned,
            "executed_path": self.executed_path,
            "playing": self.playing,
            "safety": {"enabled": self.safety_enabled,
                       "interventions": self.safety.interventions,
                       "in_loop": self.safety.in_loop(),
                       "battery": battery_info},
        }
