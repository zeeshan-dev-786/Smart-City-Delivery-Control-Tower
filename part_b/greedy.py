"""Part B: Greedy Best-First Search implemented from scratch."""

from __future__ import annotations

import heapq

from part_b.heuristics import DEFAULT_HEURISTIC, HEURISTICS
from part_b.search_problem import (
    DeliverySearchProblem,
    DeliveryState,
    Meter,
    ParentMap,
    SearchResult,
    build_result,
    reconstruct_path,
)


def greedy_search(
    problem: DeliverySearchProblem,
    heuristic_name: str = DEFAULT_HEURISTIC,
    max_nodes: int | None = None,
    track_memory: bool = True,
) -> SearchResult:
    """Find a delivery route using Greedy Best-First Search: f(n) = h(n)."""
    h_fn = HEURISTICS[heuristic_name]
    meter = Meter(track_memory)
    start = problem.initial_state()
    counter = 0
    frontier: list[tuple[float, int, DeliveryState, float]] = [(h_fn(problem, start), counter, start, 0.0)]
    parent: ParentMap = {start: (None, None)}
    nodes_expanded = 0
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        _, _, state, g_cost = heapq.heappop(frontier)
        if problem.is_goal(state):
            actions, path = reconstruct_path(parent, state)
            return build_result(problem, meter, "Greedy", heuristic_name, nodes_expanded, max_frontier,
                                "goal_reached", actions, path, g_cost)
        if max_nodes is not None and nodes_expanded >= max_nodes:
            return build_result(problem, meter, "Greedy", heuristic_name, nodes_expanded, max_frontier,
                                "node_limit")

        nodes_expanded += 1
        for action, nxt, step_cost in problem.successors(state):
            if nxt in parent:
                continue
            h_nxt = h_fn(problem, nxt)
            if h_nxt == float("inf"):
                continue  # dead end: some remaining stop cannot be reached from here
            parent[nxt] = (state, action)
            counter += 1
            heapq.heappush(frontier, (h_nxt, counter, nxt, g_cost + step_cost))

    return build_result(problem, meter, "Greedy", heuristic_name, nodes_expanded, max_frontier, "exhausted")
