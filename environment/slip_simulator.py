"""Stochastic execution simulator applying slip probability and wind drift."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from environment.transitions import WAIT_ACTION, WAIT_COST, is_move_legal
from environment.world import DRIFT_COST_FACTOR, GridWorld


def _orthogonal_directions(action: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    dr, dc = action
    return (-dc, dr), (dc, -dr)


@dataclass
class StepOutcome:
    """Result of executing an intended action in the stochastic world."""

    intended_action: tuple[int, int]
    actual_pos: tuple[int, int]
    step_cost: float
    slipped: bool
    wind_drifted: bool


def simulate_stochastic_step(
    world: GridWorld,
    pos: tuple[int, int],
    intended_action: tuple[int, int],
    current_time: int,
    rng: np.random.Generator,
) -> StepOutcome:
    """Execute ``intended_action`` with ``slip_probability`` and ``wind_drift``."""
    if intended_action == WAIT_ACTION:
        return StepOutcome(
            intended_action=intended_action,
            actual_pos=pos,
            step_cost=WAIT_COST,
            slipped=False,
            wind_drifted=False,
        )

    slipped = False
    chosen_action = intended_action

    # 1. Slip model: perpendicular deflection with probability world.slip_probability
    if rng.random() < world.slip_probability:
        ortho1, ortho2 = _orthogonal_directions(intended_action)
        candidates = [ortho1, ortho2] if rng.random() < 0.5 else [ortho2, ortho1]
        for cand in candidates:
            if is_move_legal(world, pos, cand, at_time=current_time):
                chosen_action = cand
                slipped = True
                break

    if not is_move_legal(world, pos, chosen_action, at_time=current_time):
        return StepOutcome(
            intended_action=intended_action,
            actual_pos=pos,
            step_cost=WAIT_COST,
            slipped=slipped,
            wind_drifted=False,
        )

    next_pos = (pos[0] + chosen_action[0], pos[1] + chosen_action[1])
    total_cost = float(world.cost_map[next_pos[0], next_pos[1]])

    # 2. Wind drift twist: prevailing wind may push agent +1 cell in wind_direction
    wind_drifted = False
    if world.wind_active and rng.random() < world.wind_drift_prob:
        if is_move_legal(world, next_pos, world.wind_direction, at_time=current_time):
            drifted_pos = (
                next_pos[0] + world.wind_direction[0],
                next_pos[1] + world.wind_direction[1],
            )
            next_pos = drifted_pos
            total_cost += DRIFT_COST_FACTOR * float(world.cost_map[next_pos[0], next_pos[1]])
            wind_drifted = True

    return StepOutcome(
        intended_action=intended_action,
        actual_pos=next_pos,
        step_cost=total_cost,
        slipped=slipped,
        wind_drifted=wind_drifted,
    )
