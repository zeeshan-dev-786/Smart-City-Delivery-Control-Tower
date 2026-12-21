"""Part B: Depth-Limited Search (DLS) implemented from scratch with cycle checking."""

from __future__ import annotations

from config.settings import DLS_DEPTH_LIMIT
from part_b.search_problem import (
    Cell,
    DeliverySearchProblem,
    DeliveryState,
    Meter,
    SearchResult,
    build_result,
)

MEMORY_CHECK_EVERY = 50  # expansions between two memory-limit checks


def dls_search(
    problem: DeliverySearchProblem,
    depth_limit: int = DLS_DEPTH_LIMIT,
    max_nodes: int | None = None,
    memory_limit_kb: float | None = None,
    prune_repeats: bool = False,
    track_memory: bool = True,
) -> SearchResult:
    """Depth-first search that never goes deeper than ``depth_limit``.

    ``on_path`` holds the states of the current path only, so a state is never revisited on the
    current path (no cycles) while memory stays proportional to the depth.

    ``prune_repeats=True`` also remembers, for each state, the largest remaining depth that has
    already failed, and skips it when reached again with no more depth left. It uses more memory
    but keeps the interactive UI fast. All memory experiments use the pure version (False).
    """
    meter = Meter(track_memory)
    start = problem.initial_state()
    nodes_expanded = 0
    max_depth_seen = 0
    actions: list[Cell] = []
    path: list[Cell] = [start[0]]
    on_path: set[DeliveryState] = {start}
    failed_with: dict[DeliveryState, int] = {}
    goal_cost = float("inf")

    def visit(state: DeliveryState, remaining: int, g_cost: float) -> str:
        """Return 'goal_reached', 'cutoff', 'failure', 'node_limit' or 'memory_limit'."""
        nonlocal nodes_expanded, max_depth_seen, goal_cost
        max_depth_seen = max(max_depth_seen, len(actions))
        if problem.is_goal(state):
            goal_cost = g_cost
            return "goal_reached"
        if remaining == 0:
            return "cutoff"
        if prune_repeats and failed_with.get(state, -1) >= remaining:
            return "cutoff"
        if max_nodes is not None and nodes_expanded >= max_nodes:
            return "node_limit"
        if memory_limit_kb is not None and nodes_expanded % MEMORY_CHECK_EVERY == 0:
            if meter.peak_kb() >= memory_limit_kb:
                return "memory_limit"

        nodes_expanded += 1
        any_cutoff = False
        for action, nxt, step_cost in problem.successors(state):
            if nxt in on_path:
                continue  # avoid revisiting states on the current path
            on_path.add(nxt)
            actions.append(action)
            path.append(nxt[0])
            status = visit(nxt, remaining - 1, g_cost + step_cost)
            if status == "goal_reached":
                return status  # keep actions / path: they hold the solution
            on_path.remove(nxt)
            actions.pop()
            path.pop()
            if status in ("node_limit", "memory_limit"):
                return status
            any_cutoff = any_cutoff or status == "cutoff"

        if prune_repeats:
            failed_with[state] = remaining
        return "cutoff" if any_cutoff else "failure"

    reason = visit(start, depth_limit, 0.0)
    return build_result(problem, meter, "DLS", "none", nodes_expanded, max_depth_seen + 1,
                        reason, actions, path, goal_cost)
