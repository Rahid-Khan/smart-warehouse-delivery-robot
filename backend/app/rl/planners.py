"""Classical reference planners and the independent safety layer.

BFS / A* are *reference* planners: they show what an exact planner would do
on the same layout. They are never reported as RL performance. The safety
layer can veto a learned action that would hit a wall/shelf, detect loops,
and check battery feasibility; when it intervenes, that is reported, not
hidden.
"""

from __future__ import annotations

import heapq
from collections import deque

DELTAS = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # up, down, left, right


def bfs_path(env, start, goal):
    """Shortest path (list of cells incl. start/goal) or None."""
    if start == goal:
        return [start]
    queue = deque([start])
    parent = {start: None}
    while queue:
        x, y = queue.popleft()
        for dx, dy in DELTAS:
            nxt = (x + dx, y + dy)
            if nxt in parent or env.is_blocked(*nxt):
                continue
            parent[nxt] = (x, y)
            if nxt == goal:
                path = [nxt]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                return path[::-1]
            queue.append(nxt)
    return None


def astar_path(env, start, goal):
    """A* shortest path with Manhattan heuristic (list of cells) or None."""
    def h(cell):
        return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])

    open_heap = [(h(start), 0, start)]
    parent = {start: None}
    cost = {start: 0}
    while open_heap:
        _, g, cell = heapq.heappop(open_heap)
        if cell == goal:
            path = [cell]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return path[::-1]
        if g > cost.get(cell, float("inf")):
            continue
        for dx, dy in DELTAS:
            nxt = (cell[0] + dx, cell[1] + dy)
            if env.is_blocked(*nxt):
                continue
            ng = g + 1
            if ng < cost.get(nxt, float("inf")):
                cost[nxt] = ng
                parent[nxt] = cell
                heapq.heappush(open_heap, (ng + h(nxt), ng, nxt))
    return None


def path_to_actions(path):
    actions = []
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        actions.append(DELTAS.index((x2 - x1, y2 - y1)))
    return actions


def delivery_plan(env, robot, pickup, drop, planner=bfs_path):
    """Full pickup+delivery plan: cells and actions, or (None, None)."""
    leg1 = planner(env, robot, pickup)
    leg2 = planner(env, pickup, drop)
    if leg1 is None or leg2 is None:
        return None, None
    cells = leg1 + leg2[1:]
    return cells, path_to_actions(cells)


class SafetyLayer:
    """Independent checks around a learned policy.

    - veto: replace an action that would collide with the best safe action
      according to the agent's own Q-values (intervention is counted).
    - loop detection: same cell visited `loop_threshold` times recently.
    - battery feasibility: can the robot still reach the charger, and can it
      complete pickup+delivery on the remaining battery?
    """

    def __init__(self, loop_threshold: int = 4):
        self.loop_threshold = loop_threshold
        self.interventions = 0
        self._recent = deque(maxlen=24)

    def reset(self):
        self.interventions = 0
        self._recent.clear()

    def observe(self, cell):
        self._recent.append(tuple(cell))

    def in_loop(self) -> bool:
        if not self._recent:
            return False
        return self._recent.count(self._recent[-1]) >= self.loop_threshold

    def safe_action(self, env, robot, action: int, q_values=None):
        """Return (action, intervened). Only vetoes certain collisions."""
        dx, dy = DELTAS[action]
        if not env.is_blocked(robot[0] + dx, robot[1] + dy):
            return action, False
        safe = [a for a, (dx, dy) in enumerate(DELTAS)
                if not env.is_blocked(robot[0] + dx, robot[1] + dy)]
        if not safe:
            return action, False
        self.interventions += 1
        if q_values is not None:
            return max(safe, key=lambda a: q_values[a]), True
        return safe[0], True

    def battery_feasible(self, env, robot, pickup, drop, carrying,
                         battery: float) -> dict:
        steps_left = int(battery / 0.02)
        to_charger = bfs_path(env, robot, env.charger_cell) \
            if env.charger_cell else None
        cells, _ = delivery_plan(env, robot,
                                 robot if carrying else pickup, drop) \
            if carrying else delivery_plan(env, robot, pickup, drop)
        return {
            "steps_of_battery_left": steps_left,
            "can_reach_charger": bool(to_charger)
            and len(to_charger) - 1 <= steps_left,
            "can_complete_delivery": bool(cells)
            and len(cells) - 1 <= steps_left,
            "delivery_steps_needed": (len(cells) - 1) if cells else None,
        }
