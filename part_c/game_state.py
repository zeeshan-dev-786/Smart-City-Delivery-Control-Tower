"""Part C: Reduced two-player game state for delivery agent (MAX) vs rival (MIN)."""

from __future__ import annotations

from dataclasses import dataclass

from environment.rival import rival_moves_at
from environment.transitions import WAIT_ACTION, get_legal_actions
from environment.world import GridWorld


@dataclass(frozen=True)
class GameState:
    """Reduced adversarial game state.

    The game is local: it is only searched while the rival is close, and only a few plies deep,
    so the search never leaves a small window around the two players.
    """

    agent_pos: tuple[int, int]
    rival_pos: tuple[int, int]
    delivered_mask: int
    is_max_turn: bool
    time_step: int
    steps_remaining: int

    def is_terminal(self, goal_mask: int) -> bool:
        return (
            self.delivered_mask == goal_mask
            or self.agent_pos == self.rival_pos
            or self.steps_remaining <= 0
        )


def get_actions(
    world: GridWorld, state: GameState, avoid_cells: frozenset[tuple[int, int]] = frozenset()
) -> list[tuple[int, int]]:
    """Legal moves of the player to move; both players obey one-way streets and closures.

    ``avoid_cells`` are cells the user told the agent to avoid. They bind the agent, not the rival.
    """
    pos = state.agent_pos if state.is_max_turn else state.rival_pos
    actions = get_legal_actions(world, pos, at_time=state.time_step, include_wait=False)
    if state.is_max_turn and avoid_cells:
        actions = [a for a in actions if (pos[0] + a[0], pos[1] + a[1]) not in avoid_cells]
    return actions or [WAIT_ACTION]


def apply_game_action(
    world: GridWorld,
    state: GameState,
    action: tuple[int, int],
    stop_to_idx: dict[tuple[int, int], int],
) -> GameState:
    """Apply a deterministic MAX or MIN action in the reduced game.

    Turn order follows the real rival speed: after the agent moves at step t, the rival moves
    only if ``rival_moves_at(t)``; otherwise the agent moves again.
    """
    if state.is_max_turn:
        nxt_pos = (state.agent_pos[0] + action[0], state.agent_pos[1] + action[1])
        nxt_mask = state.delivered_mask
        if nxt_pos in stop_to_idx:
            nxt_mask |= 1 << stop_to_idx[nxt_pos]
        return GameState(
            agent_pos=nxt_pos,
            rival_pos=state.rival_pos,
            delivered_mask=nxt_mask,
            is_max_turn=not rival_moves_at(state.time_step),
            time_step=state.time_step + 1,
            steps_remaining=state.steps_remaining - 1,
        )
    return GameState(
        agent_pos=state.agent_pos,
        rival_pos=(state.rival_pos[0] + action[0], state.rival_pos[1] + action[1]),
        delivered_mask=state.delivered_mask,
        is_max_turn=True,
        time_step=state.time_step,
        steps_remaining=state.steps_remaining,
    )
