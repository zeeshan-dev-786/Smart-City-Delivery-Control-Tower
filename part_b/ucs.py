"""Part B: Uniform-Cost Search (UCS) implemented from scratch."""

from __future__ import annotations

import heapq

from part_b.search_problem import (
    DeliverySearchProblem,
    DeliveryState,
    Meter,
    ParentMap,
    SearchResult,
    build_result,
    reconstruct_path,
)


def ucs_search(
    problem: DeliverySearchProblem,
    max_nodes: int | None = None,
    track_memory: bool = True,
) -> SearchResult:
    """Find a minimum-cost delivery route: always expand the state with the lowest g(n)."""
    meter = Meter(track_memory)
    start = problem.initial_state()
    counter = 0  # tie-breaker so the heap never has to compare states
    frontier: list[tuple[float, int, DeliveryState]] = [(0.0, counter, start)]
    best_g: dict[DeliveryState, float] = {start: 0.0}
    parent: ParentMap = {start: (None, None)}
    explored: set[DeliveryState] = set()
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        g_cost, _, state = heapq.heappop(frontier)
        if state in explored:
            continue  # an outdated, more expensive copy
        if problem.is_goal(state):
            actions, path = reconstruct_path(parent, state)
            return build_result(problem, meter, "UCS", "none", len(explored), max_frontier,
                                "goal_reached", actions, path, g_cost)
        if max_nodes is not None and len(explored) >= max_nodes:
            return build_result(problem, meter, "UCS", "none", len(explored), max_frontier, "node_limit")

        explored.add(state)
        for action, nxt, step_cost in problem.successors(state):
            new_g = g_cost + step_cost
            if nxt not in explored and new_g < best_g.get(nxt, float("inf")):
                best_g[nxt] = new_g
                parent[nxt] = (state, action)
                counter += 1
                heapq.heappush(frontier, (new_g, counter, nxt))

    return build_result(problem, meter, "UCS", "none", len(explored), max_frontier, "exhausted")
