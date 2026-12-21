"""Part C: Minimax search implemented from scratch."""

from __future__ import annotations

from environment.world import GridWorld
from part_c.evaluation import DEFAULT_WEIGHTS, EvalWeights, evaluate_game_state
from part_c.game_state import GameState, apply_game_action, get_actions


def minimax_search(
    world: GridWorld,
    state: GameState,
    depth: int,
    weights: EvalWeights = DEFAULT_WEIGHTS,
) -> tuple[tuple[int, int] | None, float, int]:
    """Run depth-limited Minimax from ``state``.

    Returns ``(best_action, best_score, nodes_visited)``.
    """
    stop_to_idx = {s: i for i, s in enumerate(world.delivery_stops)}
    goal_mask = (1 << len(world.delivery_stops)) - 1
    nodes = 0

    def _minimax(cur: GameState, d: int) -> tuple[tuple[int, int] | None, float]:
        nonlocal nodes
        nodes += 1
        if d == 0 or cur.is_terminal(goal_mask):
            return None, evaluate_game_state(world, cur, goal_mask, weights)

        if cur.is_max_turn:
            best_val = float("-inf")
            best_act: tuple[int, int] | None = None
            for act in get_actions(world, cur):
                nxt = apply_game_action(world, cur, act, stop_to_idx)
                _, val = _minimax(nxt, d - 1)
                if val > best_val:
                    best_val = val
                    best_act = act
            return best_act, best_val

        best_val = float("inf")
        best_act = None
        for act in get_actions(world, cur):
            nxt = apply_game_action(world, cur, act, stop_to_idx)
            _, val = _minimax(nxt, d - 1)
            if val < best_val:
                best_val = val
                best_act = act
        return best_act, best_val

    action, score = _minimax(state, depth)
    return action, score, nodes
