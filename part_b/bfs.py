"""Part B: Breadth-First Search (BFS) implemented from scratch."""

from __future__ import annotations

from collections import deque

from part_b.search_problem import (
    DeliverySearchProblem,
    DeliveryState,
    Meter,
    ParentMap,
    SearchResult,
    build_result,
    reconstruct_path,
)


def bfs_search(
    problem: DeliverySearchProblem,
    max_nodes: int | None = None,
    track_memory: bool = True,
) -> SearchResult:
    """Find a fewest-steps delivery route using BFS (FIFO frontier)."""
    meter = Meter(track_memory)
    start = problem.initial_state()
    frontier: deque[tuple[DeliveryState, float]] = deque([(start, 0.0)])
    parent: ParentMap = {start: (None, None)}  # also serves as the "already seen" set
    nodes_expanded = 0
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        state, g_cost = frontier.popleft()
        if problem.is_goal(state):
            actions, path = reconstruct_path(parent, state)
            return build_result(problem, meter, "BFS", "none", nodes_expanded, max_frontier,
                                "goal_reached", actions, path, g_cost)
        if max_nodes is not None and nodes_expanded >= max_nodes:
            return build_result(problem, meter, "BFS", "none", nodes_expanded, max_frontier, "node_limit")

        nodes_expanded += 1
        for action, nxt, step_cost in problem.successors(state):
            if nxt not in parent:
                parent[nxt] = (state, action)
                frontier.append((nxt, g_cost + step_cost))

    return build_result(problem, meter, "BFS", "none", nodes_expanded, max_frontier, "exhausted")
