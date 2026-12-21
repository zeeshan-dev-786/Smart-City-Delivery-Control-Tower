"""Part A: World model loading and NumPy vs pure-Python cost-map benchmark."""

from __future__ import annotations

import platform
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from config.plotting import save_stamped
from config.settings import save_json, stamp
from environment.cost_map import build_cost_map_numpy, build_cost_map_python
from environment.world import GridWorld


def benchmark_cost_map(
    world: GridWorld,
    iterations: int = 1000,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Benchmark vectorized NumPy vs pure-Python loop cost-map construction."""
    grid = world.grid
    terrain_cost = world.instance["terrain_cost"]

    # Warmup
    _ = build_cost_map_numpy(grid, terrain_cost)
    _ = build_cost_map_python(grid, terrain_cost)

    t0 = time.perf_counter()
    for _ in range(iterations):
        np_map = build_cost_map_numpy(grid, terrain_cost)
    t_numpy = (time.perf_counter() - t0) / iterations

    t0 = time.perf_counter()
    for _ in range(iterations):
        py_map = build_cost_map_python(grid, terrain_cost)
    t_python = (time.perf_counter() - t0) / iterations

    assert np.array_equal(np_map, np.array(py_map)), "Cost map mismatch!"

    speedup = t_python / t_numpy if t_numpy > 0 else float("inf")
    result: dict[str, Any] = {
        "stamp": stamp(),
        "instance_id": world.instance["instance_id"],
        "grid_size": world.size,
        "iterations": iterations,
        "python_avg_ms": round(t_python * 1000.0, 6),
        "numpy_avg_ms": round(t_numpy * 1000.0, 6),
        "speedup": round(speedup, 2),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }

    if save_outputs:
        save_json("part_a_benchmark.json", result)
        fig, ax = plt.subplots(figsize=(6, 4))
        methods = ["Pure-Python Loop", "NumPy Vectorized"]
        times_ms = [result["python_avg_ms"], result["numpy_avg_ms"]]
        bars = ax.bar(methods, times_ms, color=["#d95f02", "#1b9e77"], width=0.5)
        for bar, val in zip(bars, times_ms):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"{val:.4f} ms",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylabel("Average Execution Time (ms)")
        ax.set_title(
            f"Part A Cost-Map Benchmark ({world.size}x{world.size}, {speedup:.2f}x speed-up)",
            fontsize=10,
        )
        save_stamped(fig, "part_a_benchmark.png")

    return result
