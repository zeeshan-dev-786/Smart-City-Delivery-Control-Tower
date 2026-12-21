"""Deterministic transition model incorporating terrain costs, one-way streets, and temporary blocks."""

from __future__ import annotations

from environment.world import CARDINAL_DIRS, GridWorld

WAIT_ACTION: tuple[int, int] = (0, 0)
WAIT_COST: float = 1.0


def is_move_legal(
    world: GridWorld,
    pos: tuple[int, int],
    action: tuple[int, int],
    at_time: int | None = None,
    active_blocks: frozenset[tuple[tuple[int, int], int]] | None = None,
) -> bool:
    """Return True if ``action`` from ``pos`` is legal under obstacles, one-way streets, and closures."""
    if action == WAIT_ACTION:
        return True
    if not world.static_move_legal(pos, action):
        return False

    # Temporary road-block check (either an explicit snapshot or the world's live manager)
    nxt = (pos[0] + action[0], pos[1] + action[1])
    if active_blocks is not None:
        now = 0 if at_time is None else at_time
        return not any(cell == nxt and now < expiry for cell, expiry in active_blocks)
    return not world.temp_blocks.is_blocked(nxt, at_time=at_time)


def get_legal_actions(
    world: GridWorld,
    pos: tuple[int, int],
    at_time: int | None = None,
    active_blocks: frozenset[tuple[tuple[int, int], int]] | None = None,
    include_wait: bool = True,
) -> list[tuple[int, int]]:
    """Return all legal actions from ``pos`` at ``at_time``."""
    actions = [
        act
        for act in CARDINAL_DIRS
        if is_move_legal(world, pos, act, at_time=at_time, active_blocks=active_blocks)
    ]
    if include_wait:
        actions.append(WAIT_ACTION)
    return actions


def apply_deterministic_action(
    world: GridWorld,
    pos: tuple[int, int],
    action: tuple[int, int],
) -> tuple[tuple[int, int], float]:
    """Apply a legal action exactly as intended and return ``(next_pos, terrain_cost)``."""
    if action == WAIT_ACTION:
        return pos, WAIT_COST
    nxt = (pos[0] + action[0], pos[1] + action[1])
    return nxt, float(world.cost_map[nxt])
