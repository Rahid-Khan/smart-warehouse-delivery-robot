"""
Smart Warehouse Delivery Robot - custom Gymnasium environments.

CSC-342(L) Artificial Neural Networks & Deep Learning - Major Semester Assignment
Student registration number: 15336  ->  seed S = 336 (last three digits).

Two environments share one base class so the rules can never drift apart:

* SmallWarehouseEnv : 6x6 grid, 5 shelves, fixed pickup/drop, no battery.
                      State = (robot x, robot y, carrying)  -> MultiDiscrete.
* LargeWarehouseEnv : 10x10 grid, 15 shelves, random pickup/drop each episode,
                      battery starts at 1.0 and falls 0.02 per step, one charger
                      refills it. State = 8 values
                      (robot x, y, pickup x, y, drop x, y, battery, carrying).

Reward rules (identical in both, exactly as specified in the brief):
    every step .................... -1
    hitting a wall or shelf ....... -5   (replaces the step reward, robot stays)
    picking up the parcel ......... +10  (automatic on arrival, replaces -1)
    delivering the parcel ......... +20  (episode ends, replaces -1)
    battery empty ................. -20  (episode ends, replaces -1)

Coordinates: (x, y) with x = column (0 = left), y = row (0 = top).
Actions: 0 = up, 1 = down, 2 = left, 3 = right.

Shelf placement uses seed S and is rejection-sampled until *every* free cell is
reachable from every other free cell (breadth-first search), so the pickup,
drop and charger cells can never be walled off.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Action indices (used everywhere in the project).
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = ["up", "down", "left", "right"]
_DELTAS = {UP: (0, -1), DOWN: (0, 1), LEFT: (-1, 0), RIGHT: (1, 0)}


def _all_free_cells_connected(width: int, height: int, shelves: set) -> bool:
    """True if every non-shelf cell can reach every other non-shelf cell."""
    free = [(x, y) for x in range(width) for y in range(height)
            if (x, y) not in shelves]
    if not free:
        return False
    seen = {free[0]}
    queue = deque([free[0]])
    while queue:
        x, y = queue.popleft()
        for dx, dy in _DELTAS.values():
            nxt = (x + dx, y + dy)
            if (0 <= nxt[0] < width and 0 <= nxt[1] < height
                    and nxt not in shelves and nxt not in seen):
                seen.add(nxt)
                queue.append(nxt)
    return len(seen) == len(free)


def place_shelves(width: int, height: int, n_shelves: int, seed: int,
                  reserved: set) -> set:
    """Place `n_shelves` shelves with `seed`, keeping all free cells connected.

    `reserved` cells (robot start, pickup, drop, charger) never get a shelf.
    Rejection sampling: draw a layout, keep it only if the free space is one
    connected region. Deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)
    candidates = [(x, y) for x in range(width) for y in range(height)
                  if (x, y) not in reserved]
    for _ in range(10_000):
        idx = rng.choice(len(candidates), size=n_shelves, replace=False)
        shelves = {candidates[i] for i in idx}
        if _all_free_cells_connected(width, height, shelves):
            return shelves
    raise RuntimeError("Could not place shelves with full connectivity.")


class _WarehouseBase(gym.Env):
    """Shared warehouse rules. Subclasses only set size / battery / randomisation."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 6}

    width = height = 0
    n_shelves = 0
    max_steps = 0
    has_battery = False
    random_pickup_drop = False

    def __init__(self, layout_seed: int = 336, render_mode: Optional[str] = None,
                 pickup_reward: float = 10.0, extra_shelves: int = 0,
                 extra_shelf_seed: int = 999, width: Optional[int] = None,
                 height: Optional[int] = None, n_shelves: Optional[int] = None):
        # width/height/n_shelves overrides exist only for curriculum training
        # on smaller grids first (allowed by the brief, Stage 3); the two
        # submitted warehouses always use their class defaults above.
        if width is not None:
            self.width = width
        if height is not None:
            self.height = height
        if n_shelves is not None:
            self.n_shelves = n_shelves
        super().__init__()
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.layout_seed = layout_seed
        self.pickup_reward = float(pickup_reward)

        # Fixed cells. Small warehouse: pickup/drop fixed by the brief.
        # Large warehouse: start and charger fixed, pickup/drop random per episode.
        self.start_cell = (0, 0)
        self.fixed_pickup = (self.width - 1, 0)
        self.fixed_drop = (self.width - 1, self.height - 1)
        self.charger_cell = (0, self.height - 1) if self.has_battery else None

        reserved = {self.start_cell, self.fixed_pickup, self.fixed_drop}
        if self.charger_cell:
            reserved.add(self.charger_cell)
        self.shelves = place_shelves(self.width, self.height, self.n_shelves,
                                     layout_seed, reserved)
        if extra_shelves:
            # Stress test (Stage 4): add shelves on top of the trained layout,
            # still keeping every free cell reachable.
            self.shelves = self._add_shelves(extra_shelves, extra_shelf_seed,
                                             reserved)

        self.action_space = spaces.Discrete(4)
        self._robot = self.start_cell
        self._pickup = self.fixed_pickup
        self._drop = self.fixed_drop
        self._carrying = False
        self._battery = 1.0
        self._steps = 0
        self._collisions = 0
        self._fig = None
        self._ax = None

    # ------------------------------------------------------------------ layout
    def _add_shelves(self, n_extra: int, seed: int, reserved: set) -> set:
        rng = np.random.default_rng(seed)
        shelves = set(self.shelves)
        candidates = [(x, y) for x in range(self.width) for y in range(self.height)
                      if (x, y) not in shelves and (x, y) not in reserved]
        rng.shuffle(candidates)
        added = 0
        for cell in candidates:
            if added >= n_extra:
                break
            trial = shelves | {cell}
            if _all_free_cells_connected(self.width, self.height, trial):
                shelves = trial
                added += 1
        if added < n_extra:
            raise RuntimeError(f"Only {added} extra shelves fit with connectivity.")
        return shelves

    def free_cells(self):
        return [(x, y) for x in range(self.width) for y in range(self.height)
                if (x, y) not in self.shelves]

    def is_blocked(self, x: int, y: int) -> bool:
        """True if (x, y) is outside the grid or a shelf (used for state features)."""
        return not (0 <= x < self.width and 0 <= y < self.height) \
            or (x, y) in self.shelves

    def _validate_cell(self, name: str, cell) -> tuple:
        """Validate a scenario-override cell (robot / pickup / drop).

        Overrides come from the live demo, the dashboard, and scenario
        suites, so invalid cells must fail loudly here instead of silently
        corrupting an episode.
        """
        try:
            x, y = int(cell[0]), int(cell[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"{name} cell {cell!r} is not an (x, y) pair") from exc
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError(
                f"{name} cell {(x, y)} is outside the "
                f"{self.width}x{self.height} warehouse")
        if (x, y) in self.shelves:
            raise ValueError(f"{name} cell {(x, y)} is inside a shelf")
        return (x, y)

    # ------------------------------------------------------------- gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        self._robot = self._validate_cell(
            "robot", options.get("robot", self.start_cell))
        self._carrying = bool(options.get("carrying", False))
        self._battery = float(options.get("battery", 1.0))
        if not 0.0 < self._battery <= 1.0:
            raise ValueError(f"battery must be in (0, 1], got {self._battery}")
        self._steps = 0
        self._collisions = 0

        if self.random_pickup_drop:
            # New random pickup/drop each episode. The instructor may move them
            # during the live demo via options={"pickup": (x, y), "drop": (x, y)}.
            taken = {self._robot}
            if self.charger_cell:
                taken.add(self.charger_cell)
            free = [c for c in self.free_cells() if c not in taken]
            if "pickup" in options:
                self._pickup = self._validate_cell("pickup", options["pickup"])
            else:
                self._pickup = free[int(self.np_random.integers(len(free)))]
            if "drop" in options:
                self._drop = self._validate_cell("drop", options["drop"])
            else:
                rest = [c for c in free if c != self._pickup]
                self._drop = rest[int(self.np_random.integers(len(rest)))]
        else:
            self._pickup = self._validate_cell(
                "pickup", options.get("pickup", self.fixed_pickup))
            self._drop = self._validate_cell(
                "drop", options.get("drop", self.fixed_drop))

        if self._pickup == self._drop:
            raise ValueError("pickup and drop cells must be different")
        if self.charger_cell and self.charger_cell in (self._pickup, self._drop):
            raise ValueError("pickup/drop cannot be on the charger cell")
        if not self._carrying and self._robot == self._pickup:
            raise ValueError("robot cannot start on the pickup cell "
                             "without carrying the parcel")

        return self._observation(), self._info(event="reset")

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action {action}"
        self._steps += 1
        dx, dy = _DELTAS[int(action)]
        nxt = (self._robot[0] + dx, self._robot[1] + dy)

        event = "step"
        reward = -1.0
        terminated = False

        if self.is_blocked(*nxt):
            # Hitting a wall or shelf: robot stays in place, -5 replaces -1.
            self._collisions += 1
            reward = -5.0
            event = "collision"
        else:
            self._robot = nxt

        if self.has_battery:
            self._battery = round(self._battery - 0.02, 10)
            if self._robot == self.charger_cell and self._battery < 1.0:
                self._battery = 1.0
                if event == "step":
                    event = "charged"

        if not self._carrying and self._robot == self._pickup:
            self._carrying = True
            reward = self.pickup_reward      # +10 replaces the step reward
            event = "pickup"
        elif self._carrying and self._robot == self._drop:
            reward = 20.0                    # +20 replaces the step reward
            event = "delivered"
            terminated = True

        if self.has_battery and not terminated and self._battery <= 0.0:
            self._battery = 0.0
            reward = -20.0                   # -20 replaces the step reward
            event = "battery_empty"
            terminated = True

        truncated = self._steps >= self.max_steps and not terminated
        if truncated:
            event = "step_limit"
        return self._observation(), reward, terminated, truncated, \
            self._info(event=event)

    # ------------------------------------------------------------ internals
    def _observation(self):  # overridden per warehouse
        raise NotImplementedError

    def _info(self, event: str) -> dict:
        return {
            "event": event,
            "robot": self._robot,
            "pickup": self._pickup,
            "drop": self._drop,
            "charger": self.charger_cell,
            "carrying": self._carrying,
            "battery": self._battery,
            "steps": self._steps,
            "collisions": self._collisions,
            "delivered": event == "delivered",
        }

    @property
    def robot(self):
        return self._robot

    @property
    def pickup(self):
        return self._pickup

    @property
    def drop(self):
        return self._drop

    @property
    def carrying(self):
        return self._carrying

    @property
    def battery(self):
        return self._battery

    # -------------------------------------------------------------- rendering
    def render(self):
        """Draw the warehouse. Returns an RGB array in 'rgb_array' mode."""
        import matplotlib
        if self.render_mode == "rgb_array":
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Rectangle

        if self._fig is None:
            self._fig, self._ax = plt.subplots(
                figsize=(self.width * 0.62, self.height * 0.62 + 0.4))
        ax = self._ax
        ax.clear()
        ax.set_xlim(0, self.width)
        ax.set_ylim(self.height, 0)          # row 0 at the top
        ax.set_xticks(range(self.width + 1))
        ax.set_yticks(range(self.height + 1))
        ax.grid(color="#E5EAF1", linewidth=0.8)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_aspect("equal")

        for x in range(self.width):
            for y in range(self.height):
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#F1F5F9",
                                       edgecolor="#E5EAF1", linewidth=0.8))
        for (x, y) in self.shelves:
            ax.add_patch(Rectangle((x + 0.06, y + 0.06), 0.88, 0.88,
                                   facecolor="#CBD5E1", edgecolor="#94A3B8"))
            ax.text(x + 0.5, y + 0.5, "▦", ha="center", va="center",
                    fontsize=13, color="#64748B")
        if self.charger_cell:
            cx, cy = self.charger_cell
            ax.add_patch(Rectangle((cx + 0.06, cy + 0.06), 0.88, 0.88,
                                   facecolor="#FEF3C7", edgecolor="#D97706",
                                   linewidth=2))
            ax.text(cx + 0.5, cy + 0.52, "⚡", ha="center", va="center",
                    fontsize=15)
        if not self._carrying:
            px, py = self._pickup
            ax.add_patch(Rectangle((px + 0.18, py + 0.18), 0.64, 0.64,
                                   facecolor="#EA580C", edgecolor="#C2410C",
                                   linewidth=2))
            ax.text(px + 0.5, py + 0.52, "P", ha="center", va="center",
                    fontsize=13, fontweight="bold", color="white")
        dx_, dy_ = self._drop
        ax.add_patch(Rectangle((dx_ + 0.08, dy_ + 0.08), 0.84, 0.84,
                               facecolor="#DCFCE7", edgecolor="#16A36A",
                               linewidth=2))
        ax.text(dx_ + 0.5, dy_ + 0.52, "D", ha="center", va="center",
                fontsize=13, fontweight="bold", color="#16A36A")
        rx, ry = self._robot
        ax.add_patch(Circle((rx + 0.5, ry + 0.5), 0.34, facecolor="#2563EB",
                            edgecolor="#1D4ED8", linewidth=2, zorder=5))
        ax.text(rx + 0.5, ry + 0.52, "R", ha="center", va="center",
                fontsize=12, fontweight="bold", color="white", zorder=6)
        if self._carrying:
            ax.add_patch(Rectangle((rx + 0.62, ry + 0.08), 0.3, 0.3,
                                   facecolor="#EA580C", edgecolor="#C2410C",
                                   zorder=7))

        title = (f"step {self._steps}   carrying: {'yes' if self._carrying else 'no'}")
        if self.has_battery:
            title += f"   battery: {self._battery:.2f}"
        ax.set_title(title, fontsize=11, color="#172033")
        self._fig.tight_layout()

        if self.render_mode == "rgb_array":
            self._fig.canvas.draw()
            buf = np.asarray(self._fig.canvas.buffer_rgba())
            return buf[:, :, :3].copy()
        plt.pause(0.001)
        return None

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = self._ax = None


class SmallWarehouseEnv(_WarehouseBase):
    """Stage 2 warehouse: 6x6, 5 shelves, fixed pickup/drop, no battery.

    Observation: MultiDiscrete([6, 6, 2]) = (robot x, robot y, carrying).
    Pickup and drop are fixed, so they do not need to be in the state.
    """

    width = height = 6
    n_shelves = 5
    max_steps = 100
    has_battery = False
    random_pickup_drop = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_space = spaces.MultiDiscrete([6, 6, 2])

    def _observation(self):
        return np.array([self._robot[0], self._robot[1], int(self._carrying)],
                        dtype=np.int64)


class LargeWarehouseEnv(_WarehouseBase):
    """Stage 3 warehouse: 10x10, 15 shelves, random pickup/drop, battery+charger.

    Observation: Box of 8 values =
    (robot x, robot y, pickup x, pickup y, drop x, drop y, battery, carrying).
    """

    width = height = 10
    n_shelves = 15
    max_steps = 200
    has_battery = True
    random_pickup_drop = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        m = float(self.width - 1)
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0, 0.0, 0], dtype=np.float32),
            high=np.array([m, m, m, m, m, m, 1.0, 1], dtype=np.float32),
            dtype=np.float32)

    def _observation(self):
        return np.array([self._robot[0], self._robot[1],
                         self._pickup[0], self._pickup[1],
                         self._drop[0], self._drop[1],
                         self._battery, int(self._carrying)], dtype=np.float32)


# --------------------------------------------------------------------------
# State features for the neural network (Stage 3).
#
# The brief says: "Scale all inputs to a similar range" and allows improving
# the state, e.g. distance to the target, if the change is described and
# tested with and without. `base_features` is the brief's 8 values scaled to
# [0, 1]. `enhanced_features` adds 13 values that a real robot could compute
# from its own sensors/map:
#   dx, dy to the *current* target (pickup before carrying, drop after),
#   Manhattan distance to that target, and 4 obstacle flags (wall/shelf
#   immediately up/down/left/right). The obstacle flags matter because the
#   8-value state does not contain the shelf positions at all.
# --------------------------------------------------------------------------

def base_features(obs, grid_size: int = 10) -> np.ndarray:
    """The brief's 8 state values, scaled to [0, 1]."""
    obs = np.asarray(obs, dtype=np.float32)
    scaled = obs.copy()
    scaled[:6] /= float(grid_size - 1)   # grid coordinates -> 0..1
    # battery and carrying are already in [0, 1]
    return scaled


def enhanced_features(obs, env: LargeWarehouseEnv) -> np.ndarray:
    """21 values: the scaled 8, plus quantities a real robot can compute from
    its own position, the parcel/drop/charger locations and its obstacle
    sensors:

    * dx, dy and Manhattan distance to the *current* target (pickup before
      carrying, drop after) - the brief's suggested improvement;
    * dx, dy to the charger (the 8-value state does not contain it at all);
    * 4 obstacle flags: wall/shelf immediately up/down/left/right (the
      8-value state does not contain the shelf positions either);
    * 4 values: how the Manhattan distance to the target would change if the
      robot moved up/down/left/right (-1 closer, 0 same/blocked, +1 farther).
      This does not tell the robot the best action - going around a shelf
      often means moving farther away first - it only saves the network from
      having to learn subtraction and sign functions from raw coordinates.
    """
    obs = np.asarray(obs, dtype=np.float32)
    size = env.width
    rx, ry = int(obs[0]), int(obs[1])
    carrying = obs[7] > 0.5
    tx, ty = (int(obs[4]), int(obs[5])) if carrying else (int(obs[2]), int(obs[3]))
    cx, cy = env.charger_cell
    dist = abs(tx - rx) + abs(ty - ry)
    extra = [(tx - rx) / (size - 1), (ty - ry) / (size - 1),
             dist / (2 * (size - 1)),
             (cx - rx) / (size - 1), (cy - ry) / (size - 1)]
    for dx, dy in _DELTAS.values():                     # up, down, left, right
        extra.append(float(env.is_blocked(rx + dx, ry + dy)))
    for dx, dy in _DELTAS.values():
        if env.is_blocked(rx + dx, ry + dy):
            extra.append(0.0)                           # robot would stay put
        else:
            extra.append(float(abs(tx - (rx + dx)) + abs(ty - (ry + dy)) - dist))
    return np.concatenate([base_features(obs, size),
                           np.asarray(extra, dtype=np.float32)])


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    for cls, name in [(SmallWarehouseEnv, "Small 6x6"),
                      (LargeWarehouseEnv, "Large 10x10")]:
        env = cls(layout_seed=336, render_mode="rgb_array")
        check_env(env)
        obs, info = env.reset(seed=336)
        print(f"{name}: check_env PASSED | shelves={sorted(env.shelves)}")
        print(f"  start obs={obs} pickup={info['pickup']} drop={info['drop']} "
              f"charger={info['charger']}")
        env.close()
