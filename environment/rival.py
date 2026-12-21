"""Rival behaviour: what each rival type tries to reach, and when the rival is allowed to move."""

from __future__ import annotations

from config.settings import RIVAL_MOVE_PERIOD

Cell = tuple[int, int]


def rival_moves_at(time_step: int) -> bool:
    """The rival moves on every RIVAL_MOVE_PERIOD-th step (0, 2, 4, ... for period 2)."""
    return time_step % RIVAL_MOVE_PERIOD == 0


def rival_target(rival_type: str, agent_pos: Cell, next_stop: Cell | None) -> Cell:
    """Cell the rival wants to occupy, depending on its type.

    chaser:      the agent itself
    blocker:     the agent's next delivery stop (it guards the destination)
    interceptor: the midpoint between the agent and its next stop (it cuts the agent off)
    """
    if rival_type == "chaser" or next_stop is None:
        return agent_pos
    if rival_type == "blocker":
        return next_stop
    return ((agent_pos[0] + next_stop[0]) // 2, (agent_pos[1] + next_stop[1]) // 2)
