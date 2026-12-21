"""Part B: Heuristic comparison, consistency check, inadmissible gap, closures, and IDS vs A* memory."""

from __future__ import annotations

from dataclasses import asdict
import heapq
from typing import Any

import matplotlib.pyplot as plt

from config.plotting import save_stamped
from config.settings import save_json, stamp
from environment.world import GridWorld
from part_b.astar import astar_search
from part_b.bfs import bfs_search
from part_b.dls import dls_search
from part_b.greedy import greedy_search
from part_b.heuristics import HEURISTICS
from part_b.ids import ids_search
from part_b.search_problem import DeliverySearchProblem, DeliveryState, measure
from part_b.ucs import ucs_search

COMPARED_HEURISTICS = (
    "manhattan_min",
    "farthest_stop",
    "manhattan_mst",
    "nearest_road",
    "twist_mst",
    "weighted_twist_mst",
)
MEMORY_LIMITS_KB = (16.0, 32.0, 48.0, 64.0, 128.0, 512.0)
IDS_NODE_BUDGET = 60_000


def verify_heuristics(problem: DeliverySearchProblem, names: tuple[str, ...]) -> list[dict[str, Any]]:
    """Test admissibility and consistency on EVERY reachable state, not only on expanded ones.

    The true remaining cost h* of every state comes from one backward uniform-cost search from
    all goal states. Then h(s) <= h*(s) and h(s) <= c(s, s') + h(s') are checked everywhere.
    """
    start = problem.initial_state()
    incoming: dict[DeliveryState, list[tuple[DeliveryState, float]]] = {}
    seen = {start}
    stack = [start]
    while stack:
        state = stack.pop()
        if problem.is_goal(state):
            continue
        for _, nxt, cost in problem.successors(state):
            incoming.setdefault(nxt, []).append((state, cost))
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)

    true_cost = {s: 0.0 for s in seen if problem.is_goal(s)}
    heap = [(0.0, s) for s in true_cost]
    heapq.heapify(heap)
    while heap:
        d, state = heapq.heappop(heap)
        if d > true_cost[state]:
            continue
        for prev, cost in incoming.get(state, ()):
            if d + cost < true_cost.get(prev, float("inf")):
                true_cost[prev] = d + cost
                heapq.heappush(heap, (d + cost, prev))

    edges = [(prev, nxt, cost) for nxt, sources in incoming.items() for prev, cost in sources]
    reports = []
    for name in names:
        h = {s: HEURISTICS[name](problem, s) for s in seen}
        reports.append(
            {
                "heuristic": name,
                "states_checked": len(true_cost),
                "overestimates": sum(h[s] > true_cost[s] + 1e-6 for s in true_cost),
                "transitions_checked": len(edges),
                "consistency_violations": sum(h[p] > c + h[n] + 1e-6 for p, n, c in edges),
                "h_start": round(h[start], 3),
                "true_cost_start": round(true_cost[start], 3),
            }
        )
    return reports


def memory_limit_study(world: GridWorld) -> dict[str, Any]:
    """IDS and A* under the same memory limits on a 3-stop and on the full 6-stop problem."""
    stops = world.delivery_stops
    cases = {"stops 2, 4, 5": (stops[1], stops[3], stops[4]), "all 6 stops": stops}
    study: dict[str, Any] = {"ids_node_budget": IDS_NODE_BUDGET, "cases": {}}
    for label, case_stops in cases.items():
        rows = []
        for limit in MEMORY_LIMITS_KB:
            row: dict[str, Any] = {"memory_limit_kb": limit}
            for name, search, kwargs in (
                ("IDS", ids_search, {"max_depth": 60, "max_nodes": IDS_NODE_BUDGET}),
                ("A* manhattan_min", astar_search, {"heuristic_name": "manhattan_min"}),
                ("A* twist_mst", astar_search, {"heuristic_name": "twist_mst"}),
            ):
                world.clear_cache()
                problem = DeliverySearchProblem(world, stops=case_stops)
                res = search(problem, memory_limit_kb=limit, **kwargs)
                row[name] = {
                    "found": res.found,
                    "reason": res.terminated_reason,
                    "cost": res.cost,
                    "nodes_expanded": res.nodes_expanded,
                    "peak_memory_kb": res.peak_memory_kb,
                }
            rows.append(row)
        study["cases"][label] = rows
    return study


def closure_demo(world: GridWorld) -> dict[str, Any]:
    """Shows the third twist inside the state space: the plan changes when a road is closed."""
    stop = world.delivery_stops[4]

    def plan(*closures: tuple[tuple[int, int], int]) -> Any:
        return astar_search(
            DeliverySearchProblem(world, stops=(stop,), active_blocks=frozenset(closures))
        )

    free = plan()
    cell = next(c for c in free.path[1:-1] if int(world.grid[c]) == 0)
    short, long = plan((cell, 3)), plan((cell, 40))
    wait = (0, 0)
    return {
        "target_stop": stop,
        "closed_cell": cell,
        "no_closure": {"cost": free.cost, "steps": free.steps, "waits": 0},
        "closed_until_t3": {"cost": short.cost, "steps": short.steps, "waits": short.actions.count(wait)},
        "closed_until_t40": {"cost": long.cost, "steps": long.steps, "waits": long.actions.count(wait)},
    }


def run_part_b_comparisons(world: GridWorld, save_outputs: bool = True) -> dict[str, Any]:
    """Run all required Part B comparisons on the group's instance."""
    world.temp_blocks.active_blocks.clear()

    def full_problem() -> DeliverySearchProblem:
        return DeliverySearchProblem(world)

    # 1. Full 6-stop problem: planners and heuristics
    ucs_res = measure(ucs_search, full_problem)
    bfs_res = measure(bfs_search, full_problem)
    greedy_res = measure(greedy_search, full_problem)
    astar_rows = [asdict(measure(astar_search, full_problem, heuristic_name=h)) for h in COMPARED_HEURISTICS]
    by_name = {r["heuristic_name"]: r for r in astar_rows}
    optimal = by_name["twist_mst"]["cost"]

    # 2. All six algorithms on a 1-stop problem, small enough for pure DLS / IDS
    def sub_problem() -> DeliverySearchProblem:
        return DeliverySearchProblem(world, stops=(world.delivery_stops[4],))

    all_six = [
        asdict(measure(bfs_search, sub_problem)),
        asdict(measure(ucs_search, sub_problem)),
        asdict(measure(dls_search, sub_problem, depth_limit=12)),
        asdict(measure(ids_search, sub_problem, max_depth=20)),
        asdict(measure(greedy_search, sub_problem)),
        asdict(measure(astar_search, sub_problem)),
    ]

    summary: dict[str, Any] = {
        "stamp": stamp(),
        "instance_id": world.instance["instance_id"],
        "full_6_stops": {
            "ucs": asdict(ucs_res),
            "bfs": asdict(bfs_res),
            "greedy": asdict(greedy_res),
            "astar_heuristics": astar_rows,
            "heuristic_verification": verify_heuristics(full_problem(), COMPARED_HEURISTICS),
            "inadmissible_gap_pct": round(100 * (by_name["weighted_twist_mst"]["cost"] / optimal - 1), 2),
            "greedy_gap_pct": round(100 * (greedy_res.cost / optimal - 1), 2),
        },
        "all_six_algorithms_subproblem": all_six,
        "ids_vs_astar_memory": memory_limit_study(world),
        "closure_demo": closure_demo(world),
    }
    if save_outputs:
        save_json("part_b_comparisons.json", summary)
        _plot_heuristics([asdict(ucs_res)] + astar_rows)
    return summary


def _plot_heuristics(rows: list[dict[str, Any]]) -> None:
    names = ["UCS (h = 0)"] + [r["heuristic_name"] for r in rows[1:]]
    special = {"UCS (h = 0)": "#7570b3", "twist_mst": "#1b9e77", "weighted_twist_mst": "#e7298a"}
    colors = [special.get(name, "#bdbdbd") for name in names]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, key, title, fmt in (
        (axes[0], "nodes_expanded", "Nodes expanded (6 stops)", "%.0f"),
        (axes[1], "cost", "Solution cost (6 stops)", "%.1f"),
    ):
        bars = ax.barh(names, [r[key] for r in rows], color=colors)
        ax.bar_label(bars, fmt=fmt, fontsize=8, padding=2)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.margins(x=0.14)
    fig.suptitle("Part B: A* heuristic comparison (green = ours, pink = inadmissible)", fontsize=11)
    save_stamped(fig, "part_b_heuristics.png")
