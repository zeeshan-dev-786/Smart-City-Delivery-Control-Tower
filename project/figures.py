"""Stamped figures for the project, saved under reports/project/."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config.plotting import save_stamped  # noqa: E402
from config.settings import REPORTS_DIR  # noqa: E402

PROJECT_FIG_DIR = REPORTS_DIR / "project"


TERRAIN_RGB = {-1: (0.20, 0.22, 0.25), 0: (0.84, 0.86, 0.88), 1: (0.61, 0.80, 0.56), 2: (0.69, 0.52, 0.38), 3: (0.45, 0.73, 0.94)}


def draw_city(ax, world, title: str | None = None, shade: dict | None = None) -> None:
    """Terrain map (road grey, grass green, mud brown, ford blue, obstacles dark) with the depot."""
    import numpy as np

    img = np.array([[TERRAIN_RGB[int(v)] for v in row] for row in world.grid])
    ax.imshow(img, interpolation="nearest")
    if shade:  # e.g. risk per cell
        overlay = np.full(world.grid.shape, np.nan)
        for (r, c), v in shade.items():
            overlay[r, c] = v
        ax.imshow(overlay, cmap="Reds", alpha=0.45, vmin=0, vmax=max(0.05, float(np.nanmax(overlay))))
    ax.scatter([world.start[1]], [world.start[0]], marker="s", s=90, c="black", zorder=5)
    ax.text(world.start[1], world.start[0], "D", color="white", ha="center", va="center", fontsize=7, zorder=6)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


def save(fig: plt.Figure, name: str) -> str:
    PROJECT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    save_stamped(fig, f"project/{name}")
    return str(PROJECT_FIG_DIR / name)
