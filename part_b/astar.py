"""Part B: A* Search implemented from scratch with optional consistency & memory checks."""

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

MEMORY_CHECK_EVERY = 10  # expansions between two memory-limit checks


def astar_search(
    problem: DeliverySearchProblem,
    heuristic_name: str = DEFAULT_HEURISTIC,
    max_nodes: int | None = None,
    memory_limit_kb: float | None = None,
    track_memory: bool = True,
) -> SearchResult:
    """Find a delivery route using A*: f(n) = g(n) + h(n)."""
    h_fn = HEURISTICS[heuristic_name]
    meter = Meter(track_memory)
    start = problem.initial_state()
    counter = 0
    frontier: list[tuple[float, int, float, DeliveryState]] = [(h_fn(problem, start), counter, 0.0, start)]
    best_g: dict[DeliveryState, float] = {start: 0.0}
    parent: ParentMap = {start: (None, None)}
    explored: set[DeliveryState] = set()
    max_frontier = 1

    def finish(reason: str, actions=None, path=None, cost: float = float("inf")) -> SearchResult:
        return build_result(problem, meter, "A*", heuristic_name, len(explored), max_frontier,
                            reason, actions, path, cost)

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        _, _, g_cost, state = heapq.heappop(frontier)
        if state in explored:
            continue
        if problem.is_goal(state):
            actions, path = reconstruct_path(parent, state)
            return finish("goal_reached", actions, path, g_cost)
        if memory_limit_kb is not None and len(explored) % MEMORY_CHECK_EVERY == 0:
            if meter.peak_kb() >= memory_limit_kb:
                return finish("memory_limit")
        if max_nodes is not None and len(explored) >= max_nodes:
            return finish("node_limit")

        explored.add(state)
        for action, nxt, step_cost in problem.successors(state):
            new_g = g_cost + step_cost
            if nxt in explored or new_g >= best_g.get(nxt, float("inf")):
                continue
            h_nxt = h_fn(problem, nxt)
            if h_nxt == float("inf"):
                continue  # dead end: some remaining stop cannot be reached from here
            best_g[nxt] = new_g
            parent[nxt] = (state, action)
            counter += 1
            heapq.heappush(frontier, (new_g + h_nxt, counter, new_g, nxt))

    return finish("exhausted")
