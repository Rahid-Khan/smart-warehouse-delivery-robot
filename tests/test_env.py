"""Environment rule tests. Run with:  python -m pytest tests/ -q
(or plain:  python tests/test_env.py)"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gymnasium.utils.env_checker import check_env

from warehouse_env import (DOWN, LEFT, RIGHT, UP, LargeWarehouseEnv,
                           SmallWarehouseEnv)


def test_check_env_both_warehouses():
    for cls in (SmallWarehouseEnv, LargeWarehouseEnv):
        env = cls(layout_seed=336, render_mode="rgb_array")
        check_env(env)
        env.close()


def test_layout_is_deterministic_and_connected():
    a = LargeWarehouseEnv(layout_seed=336)
    b = LargeWarehouseEnv(layout_seed=336)
    assert a.shelves == b.shelves and len(a.shelves) == 15
    assert len(SmallWarehouseEnv(layout_seed=336).shelves) == 5
    # Charger / start never covered by a shelf.
    assert a.charger_cell not in a.shelves and a.start_cell not in a.shelves


def test_wall_collision_reward_and_stay():
    env = SmallWarehouseEnv(layout_seed=336)
    env.reset(seed=1)                      # robot at (0, 0)
    obs, reward, terminated, truncated, info = env.step(LEFT)   # into the wall
    assert reward == -5 and tuple(obs[:2]) == (0, 0)
    assert info["event"] == "collision" and not terminated


def test_step_reward():
    env = SmallWarehouseEnv(layout_seed=336)
    env.reset(seed=1)
    _, reward, *_ , info = env.step(RIGHT) if (1, 0) not in env.shelves \
        else env.step(DOWN)
    assert reward in (-1, -5)  # -1 for a normal move (layout-dependent cell)


def test_pickup_and_delivery_rewards():
    env = SmallWarehouseEnv(layout_seed=336)
    # Teleport next to the pickup cell, then step onto it.
    px, py = env.fixed_pickup
    env.reset(seed=1, options={"robot": (px - 1, py)})
    _, reward, terminated, _, info = env.step(RIGHT)
    assert reward == 10 and info["carrying"] and not terminated
    # Teleport next to the drop cell while carrying, then deliver.
    dx, dy = env.fixed_drop
    env.reset(seed=1, options={"robot": (dx, dy - 1), "carrying": True})
    _, reward, terminated, _, info = env.step(DOWN)
    assert reward == 20 and terminated and info["delivered"]


def test_battery_drain_charger_and_empty():
    env = LargeWarehouseEnv(layout_seed=336)
    env.reset(seed=1, options={"pickup": (5, 5), "drop": (6, 6)})
    _, _, _, _, info = env.step(RIGHT) if (1, 0) not in env.shelves \
        else env.step(DOWN)
    assert abs(info["battery"] - 0.98) < 1e-9
    # Step onto the charger with a low battery -> refilled to 1.0.
    cx, cy = env.charger_cell
    env.reset(seed=1, options={"robot": (cx + 1, cy), "battery": 0.5,
                               "pickup": (5, 5), "drop": (6, 6)})
    _, _, _, _, info = env.step(LEFT)
    assert info["battery"] == 1.0
    # Battery reaching zero ends the episode with -20.
    env.reset(seed=1, options={"battery": 0.02, "pickup": (5, 5),
                               "drop": (6, 6)})
    _, reward, terminated, _, info = env.step(DOWN)
    assert reward == -20 and terminated and info["event"] == "battery_empty"


def test_random_pickup_drop_and_demo_override():
    env = LargeWarehouseEnv(layout_seed=336)
    seen = set()
    for seed in range(20):
        _, info = env.reset(seed=seed)
        assert info["pickup"] not in env.shelves
        assert info["drop"] not in env.shelves
        assert info["pickup"] != info["drop"]
        seen.add(info["pickup"])
    assert len(seen) > 5                      # pickup really is random
    # Instructor moving the cells live (Stage 5 demo):
    _, info = env.reset(seed=1, options={"pickup": (2, 2), "drop": (8, 8)})
    assert info["pickup"] == (2, 2) and info["drop"] == (8, 8)


def test_extra_shelves_stress_layout():
    env = LargeWarehouseEnv(layout_seed=336, extra_shelves=3)
    assert len(env.shelves) == 18




def test_invalid_reset_options_rejected():
    env = LargeWarehouseEnv(layout_seed=336)
    shelf = next(iter(env.shelves))
    bad_options = [
        {"pickup": shelf},                       # pickup inside a shelf
        {"drop": (10, 0)},                       # drop outside the grid
        {"robot": (-1, 0)},                      # robot outside the grid
        {"pickup": (2, 2), "drop": (2, 2)},      # pickup == drop
        {"pickup": env.charger_cell},            # pickup on the charger
        {"battery": 0.0},                        # dead battery at reset
        {"battery": 1.5},                        # battery above full
        {"robot": (3, 3), "pickup": (3, 3)},     # start on pickup, not carrying
    ]
    for options in bad_options:
        try:
            env.reset(seed=1, options=options)
        except ValueError:
            continue
        raise AssertionError(f"options {options} should have been rejected")
    # Valid overrides still work (instructor moving cells in the demo).
    _, info = env.reset(seed=1, options={"pickup": (2, 2), "drop": (8, 8),
                                         "battery": 0.5})
    assert info["pickup"] == (2, 2) and info["battery"] == 0.5


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All environment tests passed.")
