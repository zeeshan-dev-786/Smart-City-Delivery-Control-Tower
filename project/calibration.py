"""Measure the time model with the OEL simulator: slip_factor and wind_reserve.

slip_factor  = mean real cost / mean planned cost, with slips on and wind and closures off.
wind_reserve = mean real cost / mean planned (wind-aware) cost - 1, with wind on and slips and
               closures off: the extra that wind pushes cost beyond the expected surcharge the
               planner already includes. It feeds rule (f) of the CSP.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from environment.world import GridWorld
from experiments.stats import mean_ci_95
from project.api import CostModel
from project.legsim import drive_leg

Cell = tuple[int, int]


@contextmanager
def world_variant(world: GridWorld, slip: float | None = None, wind: float | None = None, closures: bool | None = None):
    """Temporarily change slip, wind or closures of the shared world."""
    old = (world.slip_probability, world.wind_drift_prob, world.temp_blocks.enabled)
    try:
        if slip is not None:
            world.slip_probability = slip
        if wind is not None:
            world.wind_drift_prob = wind
        if closures is not None:
            world.temp_blocks.enabled = closures
        world.clear_cache()
        yield world
    finally:
        world.slip_probability, world.wind_drift_prob, world.temp_blocks.enabled = old
        world.temp_blocks.reset()
        world.clear_cache()


def leg_pairs(world: GridWorld, customers: list[Cell], n: int, rng: np.random.Generator) -> list[tuple[Cell, Cell]]:
    nodes = [world.start, *customers]
    pairs = []
    while len(pairs) < n:
        a, b = (nodes[i] for i in rng.choice(len(nodes), 2, replace=False))
        pairs.append((a, b))
    return pairs


def _ratio(world: GridWorld, pairs, seed: int, wind_aware: bool) -> tuple[float, list[float]]:
    model = CostModel(world, wind_aware=wind_aware)
    rng = np.random.default_rng(seed)
    real, plan, per = 0.0, 0.0, []
    for a, b in pairs:
        p = model.cost(a, b)
        r = drive_leg(world, model, a, b, rng).cost
        real += r
        plan += p
        per.append(r / p)
    return real / plan, per


def calibrate(world: GridWorld, customers: list[Cell], seed: int, n_legs: int = 200) -> dict:
    pairs = leg_pairs(world, customers, n_legs, np.random.default_rng(seed))
    with world_variant(world, wind=0.0, closures=False):
        slip_factor, slip_per = _ratio(world, pairs, seed + 1, wind_aware=False)
    with world_variant(world, slip=0.0, closures=False):
        wind_ratio, wind_per = _ratio(world, pairs, seed + 2, wind_aware=True)
    # The same measurement on a rainy day (slip +0.10, wind 0.25): the tower knows the weather in
    # the morning, so it can time a rainy day's schedule with these values.
    with world_variant(world, slip=world.slip_probability + 0.10, wind=0.0, closures=False):
        rain_slip, _ = _ratio(world, pairs, seed + 3, wind_aware=False)
    with world_variant(world, slip=0.0, wind=0.25, closures=False):
        rain_wind, _ = _ratio(world, pairs, seed + 4, wind_aware=True)
    return {
        "slip_factor_rain": round(rain_slip, 4),
        "wind_reserve_rain": round(max(0.0, rain_wind - 1.0), 4),
        "n_legs": n_legs,
        "slip_probability": world.slip_probability,
        "slip_factor": round(slip_factor, 4),
        "slip_ratio_per_leg": mean_ci_95(slip_per),
        "wind_reserve": round(max(0.0, wind_ratio - 1.0), 4),
        "wind_ratio_per_leg": mean_ci_95(wind_per),
    }
