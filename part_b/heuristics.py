"""Part B: our twist-aware MST heuristic, the baselines, ablated versions, and an inadmissible variant.

Notation: U = undelivered stops, c_min = cheapest terrain cost, d1 = Manhattan distance,
D(a, b) = cheapest planning cost from a to b obeying obstacles, one-way streets and the expected
wind surcharge, but ignoring temporary closures (GridWorld.road_distance).
"""

from __future__ import annotations

from typing import Callable, Sequence

from part_b.search_problem import Cell, DeliverySearchProblem, DeliveryState

HeuristicFn = Callable[[DeliverySearchProblem, DeliveryState], float]
INF = float("inf")


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def prim_mst_weight(nodes: Sequence[Cell], weight: Callable[[Cell, Cell], float]) -> float:
    """Weight of the minimum spanning tree over ``nodes`` (Prim's algorithm, from scratch)."""
    if len(nodes) < 2:
        return 0.0
    cheapest_link = {node: weight(nodes[0], node) for node in nodes[1:]}
    total = 0.0
    while cheapest_link:
        nearest = min(cheapest_link, key=cheapest_link.get)
        total += cheapest_link.pop(nearest)
        for node in cheapest_link:
            cheapest_link[node] = min(cheapest_link[node], weight(nearest, node))
    return total


def zero_heuristic(problem: DeliverySearchProblem, state: DeliveryState) -> float:
    return 0.0


def manhattan_min_baseline(problem: DeliverySearchProblem, state: DeliveryState) -> float:
    """Baseline 1: c_min * Manhattan distance to the nearest undelivered stop."""
    todo = problem.undelivered_stops(state)
    return problem.min_terrain_cost * min((manhattan(state[0], u) for u in todo), default=0)


def farthest_stop_baseline(problem: DeliverySearchProblem, state: DeliveryState) -> float:
    """Baseline 2: c_min * Manhattan distance to the farthest undelivered stop."""
    todo = problem.undelivered_stops(state)
    return problem.min_terrain_cost * max((manhattan(state[0], u) for u in todo), default=0)


def manhattan_mst_baseline(problem: DeliverySearchProblem, state: DeliveryState) -> float:
    """Baseline 3 (textbook): nearest stop + MST, both using c_min * Manhattan distance."""
    todo = problem.undelivered_stops(state)
    key = ("manhattan", state[1])
    if key not in problem.mst_cache:
        problem.mst_cache[key] = problem.min_terrain_cost * prim_mst_weight(todo, manhattan)
    return manhattan_min_baseline(problem, state) + problem.mst_cache[key]


def nearest_road_heuristic(problem: DeliverySearchProblem, state: DeliveryState) -> float:
    """Ablation of twist_mst: only min D(pos, u), the MST component removed."""
    pos = state[0]
    return min(
        (
            problem.world.road_distance(u, problem.wind_aware).get(pos, INF)
            for u in problem.undelivered_stops(state)
        ),
        default=0.0,
    )


def twist_mst_heuristic(problem: DeliverySearchProblem, state: DeliveryState) -> float:
    """Our heuristic: h(s) = min_u D(pos, u) + MST(U, w), with w(a, b) = min(D(a, b), D(b, a)).

    The twists are inside D: one-way streets make D direction dependent and wind raises step
    costs. Taking the cheaper direction for w keeps every tree edge a lower bound.

    Admissible: any completion visits U in some order u1, ..., uk and costs at least
    D(pos, u1) + sum D(ui, ui+1) >= min_u D(pos, u) + (weight of the spanning path)
    >= min_u D(pos, u) + MST(U, w). Closures, avoided terrain and a required order only
    remove options, so they can only raise the true cost.

    The MST depends only on the delivered mask, so it is computed once per mask and cached.
    """
    key = ("road", state[1])
    if key not in problem.mst_cache:
        distance = problem.world.road_distance

        def weight(a: Cell, b: Cell) -> float:
            return min(
                distance(b, problem.wind_aware).get(a, INF),
                distance(a, problem.wind_aware).get(b, INF),
            )

        problem.mst_cache[key] = prim_mst_weight(problem.undelivered_stops(state), weight)
    return nearest_road_heuristic(problem, state) + problem.mst_cache[key]


def weighted_twist_mst(
    problem: DeliverySearchProblem, state: DeliveryState, weight: float = 3.0
) -> float:
    """Intentionally inadmissible: 3 * twist_mst overestimates, so A* is faster but may be worse."""
    return weight * twist_mst_heuristic(problem, state)


DEFAULT_HEURISTIC = "twist_mst"
HEURISTICS: dict[str, HeuristicFn] = {
    "twist_mst": twist_mst_heuristic,
    "manhattan_min": manhattan_min_baseline,
    "farthest_stop": farthest_stop_baseline,
    "manhattan_mst": manhattan_mst_baseline,
    "nearest_road": nearest_road_heuristic,
    "weighted_twist_mst": weighted_twist_mst,
    "zero": zero_heuristic,
}
