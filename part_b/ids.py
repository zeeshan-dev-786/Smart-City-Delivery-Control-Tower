"""Part B: Iterative Deepening Search (IDS) implemented from scratch."""

from __future__ import annotations

from part_b.dls import dls_search
from part_b.search_problem import DeliverySearchProblem, Meter, SearchResult, build_result


def ids_search(
    problem: DeliverySearchProblem,
    max_depth: int = 35,
    max_nodes: int | None = None,
    memory_limit_kb: float | None = None,
    prune_repeats: bool = False,
    track_memory: bool = True,
) -> SearchResult:
    """Repeat DLS with limits 0, 1, 2, ... so the first solution found has the fewest steps."""
    meter = Meter(track_memory)
    total_expanded = 0
    max_stack = 0
    reason = "depth_limit"

    for depth in range(max_depth + 1):
        result = dls_search(
            problem,
            depth_limit=depth,
            max_nodes=None if max_nodes is None else max_nodes - total_expanded,
            memory_limit_kb=memory_limit_kb,
            prune_repeats=prune_repeats,
            track_memory=track_memory,
        )
        total_expanded += result.nodes_expanded
        max_stack = max(max_stack, result.max_frontier_size)
        if result.found:
            return build_result(problem, meter, "IDS", "none", total_expanded, max_stack,
                                "goal_reached", result.actions, result.path, result.cost)
        if result.terminated_reason != "cutoff":  # node limit, memory limit, or nothing deeper exists
            reason = result.terminated_reason
            break

    return build_result(problem, meter, "IDS", "none", total_expanded, max_stack, reason)
