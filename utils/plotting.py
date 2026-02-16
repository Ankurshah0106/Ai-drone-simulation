from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_episode(
    trajectory: np.ndarray,
    goal: np.ndarray,
    obstacles: list[tuple[np.ndarray, float]],
    map_size: float,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, map_size)
    ax.set_ylim(0, map_size)
    ax.set_aspect("equal")
    ax.set_title(title)

    for center, radius in obstacles:
        circle = plt.Circle(center, radius, color="#ca3e47", alpha=0.5)
        ax.add_patch(circle)

    ax.plot(trajectory[:, 0], trajectory[:, 1], color="#1a4ba8", linewidth=2, label="drone path")
    ax.scatter(trajectory[0, 0], trajectory[0, 1], c="#22a06b", s=80, label="start")
    ax.scatter(goal[0], goal[1], c="#ff8a00", s=100, label="goal")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()
