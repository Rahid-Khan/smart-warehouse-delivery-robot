"""All figures for the report: learning curves, learned policy, comparisons."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from warehouse_env import ACTION_NAMES, SmallWarehouseEnv

ARROWS = {0: (0, -0.32), 1: (0, 0.32), 2: (-0.32, 0), 3: (0.32, 0)}


def moving_average(values, window=200):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        window = max(1, len(values) // 10)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_q_learning_curve(history: dict, path: str):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    returns = history["returns"]
    axes[0].plot(returns, color="#CBD5E1", linewidth=0.5, alpha=0.6,
                 label="episode return")
    axes[0].plot(moving_average(returns), color="#2563EB", linewidth=2,
                 label="moving average (200)")
    axes[0].set_xlabel("Training episode")
    axes[0].set_ylabel("Return")
    axes[0].set_title("Q-learning: return per episode (small 6x6)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    success = np.asarray(history["successes"]) * 100
    axes[1].plot(moving_average(success), color="#16A36A", linewidth=2)
    axes[1].set_xlabel("Training episode")
    axes[1].set_ylabel("Success rate (%)")
    axes[1].set_ylim(-5, 105)
    axes[1].set_title("Q-learning: delivery success (moving average)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_policy(Q: np.ndarray, path: str):
    """Learned greedy policy before pickup (left) and after pickup (right)."""
    env = SmallWarehouseEnv(layout_seed=336)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for carrying, ax in enumerate(axes):
        ax.set_xlim(0, 6)
        ax.set_ylim(6, 0)
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        ax.grid(color="#E5EAF1")
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_aspect("equal")
        for x in range(6):
            for y in range(6):
                if (x, y) in env.shelves:
                    ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#CBD5E1"))
                    continue
                action = int(np.argmax(Q[x, y, carrying]))
                dx, dy = ARROWS[action]
                ax.annotate("", xy=(x + 0.5 + dx, y + 0.5 + dy),
                            xytext=(x + 0.5 - dx, y + 0.5 - dy),
                            arrowprops=dict(arrowstyle="->", color="#2563EB",
                                            linewidth=1.6))
        for cell, label, colour in [(env.start_cell, "S", "#172033"),
                                    (env.fixed_pickup, "P", "#EA580C"),
                                    (env.fixed_drop, "D", "#16A36A")]:
            ax.text(cell[0] + 0.5, cell[1] + 0.5, label, ha="center",
                    va="center", fontsize=13, fontweight="bold", color=colour,
                    bbox=dict(boxstyle="circle,pad=0.25", facecolor="white",
                              edgecolor=colour))
        ax.set_title("Before pickup (go to P)" if carrying == 0
                     else "After pickup (go to D)")
    fig.suptitle("Learned Q-learning policy (greedy action in every cell; "
                 "brown = shelf)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_dqn_curves(histories: dict, path: str):
    """histories: {label: [history per seed]} - mean success curve per method."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    colours = {"DQN": "#7C3AED", "Double DQN": "#2563EB"}
    for label, runs in histories.items():
        colour = colours.get(label, None)
        for run in runs:
            axes[0].plot(moving_average(np.asarray(run["successes"]) * 100, 200),
                         color=colour, alpha=0.35, linewidth=1)
            axes[1].plot(moving_average(run["returns"], 200),
                         color=colour, alpha=0.35, linewidth=1)
        mean_success = np.mean([moving_average(np.asarray(r["successes"]) * 100, 200)
                                for r in runs], axis=0)
        mean_return = np.mean([moving_average(r["returns"], 200) for r in runs],
                              axis=0)
        axes[0].plot(mean_success, color=colour, linewidth=2.4,
                     label=f"{label} (mean of {len(runs)} seeds)")
        axes[1].plot(mean_return, color=colour, linewidth=2.4, label=label)
    axes[0].set_xlabel("Training episode")
    axes[0].set_ylabel("Success rate (%)")
    axes[0].set_ylim(-5, 105)
    axes[0].set_title("Large 10x10: delivery success while training")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Training episode")
    axes[1].set_ylabel("Return")
    axes[1].set_title("Large 10x10: return while training")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_layouts(path: str):
    """Side-by-side picture of both warehouses (seed S = 336 layout)."""
    from warehouse_env import LargeWarehouseEnv
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for env, ax, title in [
            (SmallWarehouseEnv(layout_seed=336), axes[0],
             "Small warehouse 6x6, 5 shelves (Stage 2)"),
            (LargeWarehouseEnv(layout_seed=336), axes[1],
             "Large warehouse 10x10, 15 shelves (Stage 3)")]:
        env.reset(seed=336)
        ax.set_xlim(0, env.width)
        ax.set_ylim(env.height, 0)
        ax.set_xticks(range(env.width + 1))
        ax.set_yticks(range(env.height + 1))
        ax.grid(color="#E5EAF1")
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_aspect("equal")
        for (x, y) in env.shelves:
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#CBD5E1"))
        marks = [(env.start_cell, "R", "#2563EB"),
                 (env.pickup, "P", "#EA580C"), (env.drop, "D", "#16A36A")]
        if env.charger_cell:
            marks.append((env.charger_cell, "⚡", "#D97706"))
        for cell, label, colour in marks:
            ax.text(cell[0] + 0.5, cell[1] + 0.5, label, ha="center",
                    va="center", fontsize=12, fontweight="bold", color=colour,
                    bbox=dict(boxstyle="circle,pad=0.22", facecolor="white",
                              edgecolor=colour))
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
