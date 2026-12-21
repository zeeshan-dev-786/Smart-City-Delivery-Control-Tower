"""Terrain cost map construction (vectorized NumPy and pure-Python baseline)."""

from __future__ import annotations

import numpy as np

TERRAIN_LABELS = ("road", "grass", "mud", "ford")


def build_cost_map_numpy(grid: np.ndarray, terrain_cost: dict[str, int]) -> np.ndarray:
    """Build a float64 cost map using vectorized NumPy indexing.

    Permanent obstacles (-1) are assigned ``np.inf``.
    """
    costs = np.array([terrain_cost[name] for name in TERRAIN_LABELS], dtype=np.float64)
    cost_map = np.full(grid.shape, np.inf, dtype=np.float64)
    valid = grid >= 0
    cost_map[valid] = costs[grid[valid]]
    return cost_map


def build_cost_map_python(grid: np.ndarray, terrain_cost: dict[str, int]) -> list[list[float]]:
    """Build the same cost map using pure-Python nested loops for benchmarking."""
    costs = [float(terrain_cost[name]) for name in TERRAIN_LABELS]
    rows, cols = grid.shape
    grid_list = grid.tolist()
    cost_map: list[list[float]] = []
    for r in range(rows):
        row_costs: list[float] = []
        for c in range(cols):
            val = grid_list[r][c]
            row_costs.append(float("inf") if val < 0 else costs[val])
        cost_map.append(row_costs)
    return cost_map
