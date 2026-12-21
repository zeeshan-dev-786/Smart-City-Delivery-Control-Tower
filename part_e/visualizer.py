"""Part E: Grid, route, twist, and rival matplotlib visualizer with mandatory group stamp.

The figures are built without pyplot. Pyplot keeps one global list of figures, and Streamlit draws
from several threads, so a fast click could break a figure that another thread was still drawing.
"""

from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np

from config.plotting import add_stamp
from environment.world import GridWorld
from part_b.search_problem import TERRAIN_NAMES
from part_c.episode import DeliveryEpisode

BLOCKED_COLOR = "#1e293b"
TERRAIN_COLORS = ("#f1f5f9", "#bbf7d0", "#d6b88d", "#93c5fd")  # road, grass, mud, ford


def _new_figure() -> tuple[Figure, Axes]:
    """A figure with a square map and fixed room for title, legend and stamp."""
    fig = Figure(figsize=(8.0, 8.9), dpi=130)
    FigureCanvasAgg(fig)
    return fig, fig.add_axes((0.075, 0.15, 0.9, 0.9 * 8.0 / 8.9))


def _draw_base_map(ax: Axes, world: GridWorld) -> None:
    """Terrain, grid lines and one-way arrows."""
    cmap = mcolors.ListedColormap([BLOCKED_COLOR, *TERRAIN_COLORS])
    ax.imshow(world.grid + 1, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    low, high = -0.5, world.size - 0.5
    edges = np.arange(low, world.size, 1)
    grid_lines = [((x, low), (x, high)) for x in edges] + [((low, y), (high, y)) for y in edges]
    ax.add_collection(LineCollection(grid_lines, colors="#ffffff", linewidths=0.7, alpha=0.85), autolim=False)
    ax.set_xticks(np.arange(0, world.size, 5))
    ax.set_yticks(np.arange(0, world.size, 5))
    ax.set_xlabel("Column", fontsize=9)
    ax.set_ylabel("Row", fontsize=9)
    if world.one_way_streets:
        rows, cols = np.array(list(world.one_way_streets)).T
        down, right = np.array(list(world.one_way_streets.values())).T
        ax.quiver(cols, rows, 0.6 * right, 0.6 * down, angles="xy", scale_units="xy", scale=1, pivot="mid",
                  color="#64748b", width=0.0025, headwidth=5, headlength=5, headaxislength=4.5, zorder=3)


def _draw_stops(ax: Axes, world: GridWorld, delivered: list, priority: tuple | None) -> None:
    ax.scatter(world.start[1], world.start[0], c="#eab308", edgecolors=BLOCKED_COLOR, linewidths=1.2,
               s=180, marker="s", zorder=6)
    for number, (r, c) in enumerate(world.delivery_stops, start=1):
        color = "#dc2626"
        if (r, c) in delivered:
            color = "#15803d"
        elif (r, c) == priority:
            color = "#f59e0b"
        ax.scatter(c, r, c=color, edgecolors="#ffffff", linewidths=1.3, s=210, zorder=6)
        ax.text(c, r, str(number), color="white", fontsize=8.5, fontweight="bold",
                ha="center", va="center", zorder=7)


def _terrain_legend(world: GridWorld) -> list:
    """Legend entries with the REAL costs of the loaded instance."""
    costs = world.instance["terrain_cost"]
    entries = [
        mpatches.Patch(facecolor=color, edgecolor="#94a3b8", label=f"{name.capitalize()} (cost {costs[name]})")
        for name, color in zip(TERRAIN_NAMES, TERRAIN_COLORS)
    ]
    return entries + [mpatches.Patch(color=BLOCKED_COLOR, label="Blocked")]


def _marker(label: str, marker: str, color: str) -> Line2D:
    return Line2D([], [], marker=marker, color=color, markeredgecolor="#0f172a", markersize=9, ls="", label=label)


def _finish(fig: Figure, ax: Axes, title: str, handles: list) -> Figure:
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=5, fontsize=8,
              facecolor="#f8fafc", edgecolor="#cbd5e1")
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=10)
    add_stamp(fig)
    return fig


def render_instance_figure(world: GridWorld) -> Figure:
    """The generated city itself (report Fig. 1)."""
    fig, ax = _new_figure()
    _draw_base_map(ax, world)
    _draw_stops(ax, world, [], None)
    handles = _terrain_legend(world) + [
        _marker("Depot", "s", "#eab308"),
        _marker("Delivery stop", "o", "#dc2626"),
        Line2D([], [], color="#64748b", marker=">", label="One-way street"),
    ]
    title = f"Instance {world.instance['instance_id']} ({world.size}x{world.size} cells)"
    return _finish(fig, ax, title, handles)


def render_episode_figure(episode: DeliveryEpisode) -> Figure:
    """Current state of a run: closures, planned and travelled route, stops, agent and rival."""
    world = episode.world
    fig, ax = _new_figure()
    _draw_base_map(ax, world)

    for (r, c), expiry in world.temp_blocks.active_blocks.items():
        if episode.time_step < expiry:
            ax.scatter(c, r, c="#f97316", marker="X", s=170, edgecolors=BLOCKED_COLOR, zorder=5)

    ahead = episode.planned_path[-len(episode.planned_actions) - 1:] if episode.planned_actions else []
    intercepted = episode.agent_pos == episode.rival_pos
    for path, style, color in (
        (ahead, "--", "#2563eb"),
        (episode.traveled_path, "-", "#dc2626" if intercepted else "#15803d"),
    ):
        if len(path) > 1:
            ax.plot([c for _, c in path], [r for r, _ in path], style, color=color, lw=2.4, alpha=0.85, zorder=4)

    pending = episode.pending_order
    _draw_stops(ax, world, episode.delivered_order, pending[0] if pending else None)
    ax.scatter(episode.agent_pos[1], episode.agent_pos[0], c="#ef4444" if intercepted else "#22c55e",
               edgecolors="#0f172a", linewidths=1.2, s=280, marker="*", zorder=8)
    if episode.rival_pos is not None:
        ax.scatter(episode.rival_pos[1], episode.rival_pos[0], c="#7c3aed", edgecolors="#0f172a",
                   linewidths=1.2, s=200, marker="^", zorder=8)

    handles = _terrain_legend(world) + [
        _marker("Agent", "*", "#22c55e"),
        _marker(f"Rival ({world.adversary_type})", "^", "#7c3aed"),
        _marker("Temporary closure", "X", "#f97316"),
        _marker("Delivered", "o", "#15803d"),
        Line2D([], [], color="#2563eb", ls="--", label="Planned route"),
    ]
    title = (
        f"Instance {world.instance['instance_id']}  |  t = {episode.time_step}  |  "
        f"Cost = {episode.total_cost:.1f}  |  "
        f"Delivered = {len(episode.delivered_order)}/{len(world.delivery_stops)}"
    )
    return _finish(fig, ax, title, handles)
