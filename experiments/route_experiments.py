"""Part E: 30-scenario route planning evaluation (seeded from CMS IDs) with 95% CIs."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from config.plotting import save_stamped
from config.settings import SCENARIO_SEED, save_json, stamp
from environment.world import GridWorld
from experiments.stats import mean_ci_95
from part_b.astar import astar_search
from part_b.bfs import bfs_search
from part_b.greedy import greedy_search
from part_b.search_problem import DeliverySearchProblem, measure
from part_b.ucs import ucs_search

N_SCENARIOS = 30
N_STOPS = 4
Scenario = tuple[tuple[int, int], tuple[tuple[int, int], ...]]

CONFIGURATIONS = {
    "BFS": (bfs_search, {}),
    "UCS": (ucs_search, {}),
    "Greedy twist_mst": (greedy_search, {"heuristic_name": "twist_mst"}),
    "A* manhattan_min": (astar_search, {"heuristic_name": "manhattan_min"}),
    "A* farthest_stop": (astar_search, {"heuristic_name": "farthest_stop"}),
    "A* manhattan_mst": (astar_search, {"heuristic_name": "manhattan_mst"}),
    "A* twist_mst": (astar_search, {"heuristic_name": "twist_mst"}),
    "A* weighted_twist_mst": (astar_search, {"heuristic_name": "weighted_twist_mst"}),
}


def generate_cms_scenarios(
    world: GridWorld, n_scenarios: int = N_SCENARIOS, n_stops: int = N_STOPS
) -> list[Scenario]:
    """Random (start, stops) scenarios in which EVERY stop can be reached."""
    rng = np.random.default_rng(SCENARIO_SEED)
    cells = [c for c in sorted(world.planning_costs()) if c not in world.one_way_streets]
    scenarios: list[Scenario] = []
    while len(scenarios) < n_scenarios:
        picks = [cells[int(i)] for i in rng.choice(len(cells), size=1 + n_stops, replace=False)]
        start, stops = picks[0], tuple(picks[1:])
        if all(a in world.road_distance(b) for a in picks for b in stops):
            scenarios.append((start, stops))
    return scenarios


def run_route_30_scenarios(world: GridWorld, save_outputs: bool = True) -> dict[str, Any]:
    """Run every configuration on the same 30 scenarios."""
    world.temp_blocks.active_blocks.clear()
    scenarios = generate_cms_scenarios(world)
    results = {
        name: [
            measure(search, lambda: DeliverySearchProblem(world, start=start, stops=stops), **kwargs)
            for start, stops in scenarios
        ]
        for name, (search, kwargs) in CONFIGURATIONS.items()
    }
    summary = {
        "stamp": stamp(),
        "instance_id": world.instance["instance_id"],
        "scenario_seed": SCENARIO_SEED,
        "n_scenarios": len(scenarios),
        "n_stops_per_scenario": N_STOPS,
        "configurations": {
            name: {
                "n_solved": sum(r.found for r in runs),
                "cost": mean_ci_95([r.cost for r in runs]),
                "gap_to_optimal_pct": mean_ci_95(
                    [100 * (r.cost / best.cost - 1) for r, best in zip(runs, results["UCS"])]
                ),
                "nodes_expanded": mean_ci_95([r.nodes_expanded for r in runs]),
                "runtime_ms": mean_ci_95([r.runtime_ms for r in runs]),
                "peak_memory_kb": mean_ci_95([r.peak_memory_kb for r in runs]),
            }
            for name, runs in results.items()
        },
    }
    if save_outputs:
        save_json("route_30_scenarios.json", summary)
        _plot(summary)
    return summary


def _plot(summary: dict[str, Any]) -> None:
    configs = summary["configurations"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, key, title in (
        (axes[0], "nodes_expanded", "Nodes expanded"),
        (axes[1], "runtime_ms", "Runtime (ms)"),
    ):
        ax.barh(
            list(configs),
            [c[key]["mean"] for c in configs.values()],
            xerr=[c[key]["margin"] for c in configs.values()],
            capsize=3,
            color=["#1b9e77" if name == "A* twist_mst" else "#bdbdbd" for name in configs],
        )
        ax.invert_yaxis()
        ax.set_title(f"{title} (mean, 95% CI)")
    fig.suptitle(
        f"Part E: {summary['n_scenarios']} scenarios with {summary['n_stops_per_scenario']} stops each "
        "(green = ours)",
        fontsize=11,
    )
    save_stamped(fig, "part_e_30_scenarios.png")
