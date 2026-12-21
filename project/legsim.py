"""Drive one vehicle from a to b in the stochastic OEL world (slip, wind, temporary closures).

Sense -> plan -> act, as in the OEL episode, but for one leg and with a CostModel:
* the van follows its cheapest route (the CostModel's cost table, the same costs plan() uses);
* after a slip or a wind push it re-plans from where it really is;
* a closure it can see on its route makes it re-plan around the closure (or wait for it);
* with a sensor outage it cannot see closures, so it only learns about one by driving into it.

Used for the time-model calibration, as the Task 3 simulator, and inside the Task 4 day loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from environment.slip_simulator import simulate_stochastic_step
from environment.transitions import WAIT_ACTION
from environment.world import CARDINAL_DIRS, GridWorld
from project.api import INF, CostModel

Cell = tuple[int, int]


@dataclass
class LegResult:
    reached: bool
    cost: float = 0.0
    steps: int = 0
    slips: int = 0
    drifts: int = 0
    replans: int = 0
    bumps: int = 0          # moves into a closure the van could not see (sensor outage)
    waits: int = 0          # steps spent waiting for a closure to open
    closures_seen: int = 0  # distinct closures that lay on the van's route (seen or not)
    path: list[Cell] = field(default_factory=list)


def next_action(model: CostModel, pos: Cell, goal: Cell, avoid: frozenset[Cell] = frozenset()) -> Cell | None:
    """First move of the cheapest route pos -> goal, never stepping into ``avoid``."""
    if avoid:
        model = model.with_changes(closed=model.closed | avoid)
    table = model.table_to(goal)
    best, best_val = None, INF
    for act in CARDINAL_DIRS:
        nxt = (pos[0] + act[0], pos[1] + act[1])
        if nxt in table and model.world.static_move_legal(pos, act):
            val = model.step_costs[nxt] + table[nxt]
            if val < best_val - 1e-9:
                best, best_val = act, val
    return best


def route_ahead(model: CostModel, pos: Cell, goal: Cell, n: int) -> list[Cell]:
    """The next ``n`` cells of the cheapest route from pos to goal."""
    cells, cur = [], pos
    for _ in range(n):
        if cur == goal:
            break
        act = next_action(model, cur, goal)
        if act is None:
            break
        cur = (cur[0] + act[0], cur[1] + act[1])
        cells.append(cur)
    return cells


def drive_leg(
    world: GridWorld,
    model: CostModel,
    start: Cell,
    goal: Cell,
    rng: np.random.Generator,
    t0: int = 0,
    sensor_outage: bool = False,
    max_steps: int = 600,
    on_step=None,
) -> LegResult:
    """Execute one leg. ``on_step(pos, t)`` may return True to stop early (e.g. interception)."""
    res = LegResult(reached=start == goal, path=[start])
    pos, t = start, t0
    known: set[Cell] = set()
    detours: dict[frozenset, CostModel] = {}
    on_route: set[Cell] = set()
    while pos != goal and res.steps < max_steps:
        world.temp_blocks.step(t, agent_pos=pos)
        live = {c for c, exp in world.temp_blocks.active_blocks.items() if exp > t}
        if not sensor_outage:
            known = live
        known &= live  # forget closures that have opened again
        # Re-plan around closures only when one lies on the next stretch of the route.
        ahead = route_ahead(model, pos, goal, 8)
        on_route.update(live & set(ahead))  # physically on the route, seen or not
        use = model
        if known & set(ahead):
            key = frozenset(known)
            if key not in detours:
                detours[key] = model.with_changes(closed=model.closed | key)
            use = detours[key]
        act = next_action(use, pos, goal)
        if act is None:  # boxed in by closures: wait for one to open
            act = WAIT_ACTION
            res.waits += 1
        nxt = (pos[0] + act[0], pos[1] + act[1])
        if act != WAIT_ACTION and nxt in live and sensor_outage:
            res.bumps += 1
            known.add(nxt)
        planned_next = nxt
        out = simulate_stochastic_step(world, pos, act, t, rng)
        res.cost += out.step_cost
        res.steps += 1
        res.slips += out.slipped
        res.drifts += out.wind_drifted
        if out.actual_pos != planned_next and act != WAIT_ACTION:
            res.replans += 1
        pos = out.actual_pos
        res.path.append(pos)
        t += 1
        if on_step is not None and on_step(pos, t):
            break
    res.reached = pos == goal
    res.closures_seen = len(on_route)
    return res
