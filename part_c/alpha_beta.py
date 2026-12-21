"""Part C: Alpha-Beta pruning with custom move ordering implemented from scratch."""

from __future__ import annotations

from environment.rival import rival_target
from environment.world import GridWorld
from part_c.evaluation import (
    DEFAULT_WEIGHTS,
    EvalWeights,
    evaluate_game_state,
    manhattan,
    nearest_undelivered,
)
from part_c.game_state import GameState, apply_game_action, get_actions


def order_actions(
    world: GridWorld, state: GameState, actions: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Our move ordering: try the moves that are probably best for the player to move first.

    MAX: closest to the next stop by road distance, then farthest from the rival, then cheapest.
    MIN: closest to the agent, then closest to the target of this rival type.
    Good moves first means alpha and beta tighten early, so more branches are cut.
    """
    if state.is_max_turn:

        def max_key(act: tuple[int, int]) -> tuple[float, float, float]:
            pos = (state.agent_pos[0] + act[0], state.agent_pos[1] + act[1])
            _, stop_dist = nearest_undelivered(world, pos, state.delivered_mask)
            return (stop_dist, -manhattan(pos, state.rival_pos), float(world.cost_map[pos]))

        return sorted(actions, key=max_key)

    next_stop, _ = nearest_undelivered(world, state.agent_pos, state.delivered_mask)
    target = rival_target(world.adversary_type, state.agent_pos, next_stop)

    def min_key(act: tuple[int, int]) -> tuple[int, int]:
        pos = (state.rival_pos[0] + act[0], state.rival_pos[1] + act[1])
        return (manhattan(pos, state.agent_pos), manhattan(pos, target))

    return sorted(actions, key=min_key)


def alpha_beta_search(
    world: GridWorld,
    state: GameState,
    depth: int,
    weights: EvalWeights = DEFAULT_WEIGHTS,
    ordered: bool = True,
    avoid_cells: frozenset[tuple[int, int]] = frozenset(),
) -> tuple[tuple[int, int] | None, float, int]:
    """Run depth-limited Alpha-Beta pruning; ``ordered=False`` switches our move ordering off.

    The agent never chooses a move onto one of ``avoid_cells`` (terrain the user wants to avoid).

    Returns ``(best_action, best_score, nodes_visited)``.
    """
    stop_to_idx = {s: i for i, s in enumerate(world.delivery_stops)}
    goal_mask = (1 << len(world.delivery_stops)) - 1
    nodes = 0

    def _ab(cur: GameState, d: int, alpha: float, beta: float) -> tuple[tuple[int, int] | None, float]:
        nonlocal nodes
        nodes += 1
        if d == 0 or cur.is_terminal(goal_mask):
            return None, evaluate_game_state(world, cur, goal_mask, weights)

        actions = get_actions(world, cur, avoid_cells)
        if ordered:
            actions = order_actions(world, cur, actions)

        if cur.is_max_turn:
            best_val = float("-inf")
            best_act: tuple[int, int] | None = None
            for act in actions:
                nxt = apply_game_action(world, cur, act, stop_to_idx)
                _, val = _ab(nxt, d - 1, alpha, beta)
                if val > best_val:
                    best_val = val
                    best_act = act
                alpha = max(alpha, best_val)
                if alpha >= beta:
                    break
            return best_act, best_val

        best_val = float("inf")
        best_act = None
        for act in actions:
            nxt = apply_game_action(world, cur, act, stop_to_idx)
            _, val = _ab(nxt, d - 1, alpha, beta)
            if val < best_val:
                best_val = val
                best_act = act
            beta = min(beta, best_val)
            if alpha >= beta:
                break
        return best_act, best_val

    action, score = _ab(state, depth, float("-inf"), float("inf"))
    return action, score, nodes
