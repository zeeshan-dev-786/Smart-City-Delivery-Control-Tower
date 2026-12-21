"""Task 3 simulator: drive a van on a random leg under random conditions and record what happened.

Every run draws the four root causes, changes the OEL world accordingly, drives one leg with the
OEL engine (project.legsim) and records the two outcomes:

Root causes (drawn from our assumed base rates)
  Weather       rain with p = 0.30  -> slip +0.10, wind drift 0.15 -> 0.25, a few more closures
  RushHour      the leg's slot is a rush-hour slot (4 of 12 slots) -> traffic: closures appear with
                p = 0.80 per step (not 0.25), up to 15 at once (not 3), for 10 steps (not 5)
  Roadworks     p = 0.20 -> the busiest road segment of the destination corridor is closed
  SensorOutage  p = 0.10 -> the van cannot see closures (it finds them by driving into them)
                and plans without the wind surcharge
Outcomes (measured, never set by hand)
  Congestion    high if at least 2 closures blocked the van's route during the leg
  Delay         yes if the leg took more than 1.2 x its expected time (slip factor x planned cost)

The probability tables are then estimated by counting these records (network.py).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from config.settings import TEMP_BLOCK_DURATION, TEMP_BLOCK_MAX_ACTIVE, TEMP_BLOCK_PROB_PER_STEP
from project.api import CostModel
from project.context import Context
from project.legsim import drive_leg

BASE_RATES = {"Weather": 0.30, "Roadworks": 0.20, "SensorOutage": 0.10}
DELAY_THRESHOLD = 1.2      # late = more than 20% over the expected drive time
CONGESTION_THRESHOLD = 2   # closures that blocked the route


@dataclass
class Conditions:
    rain: bool = False
    rush: bool = False
    roadworks: bool = False
    sensor_outage: bool = False


def apply_conditions(ctx: Context, cond: Conditions, roadwork_cells: list, t0: int, seed: int) -> None:
    """Set the shared world for one leg (call restore_world afterwards)."""
    w = ctx.world
    w.slip_probability = ctx.settings.slip_probability + (0.10 if cond.rain else 0.0)
    w.wind_drift_prob = 0.25 if cond.rain else 0.15
    tb = w.temp_blocks
    tb.reset(seed=seed)
    tb.prob_per_step = TEMP_BLOCK_PROB_PER_STEP + (0.55 if cond.rush else 0.0) + (0.10 if cond.rain else 0.0)
    tb.max_active = TEMP_BLOCK_MAX_ACTIVE + (12 if cond.rush else 0) + (2 if cond.rain else 0)
    tb.duration = TEMP_BLOCK_DURATION + (5 if cond.rush else 0)
    if cond.roadworks:
        for cell in roadwork_cells:
            tb.active_blocks[cell] = t0 + 10**6
        tb.max_active += len(roadwork_cells)
    w.clear_cache()


def restore_world(ctx: Context) -> None:
    w = ctx.world
    w.slip_probability = ctx.settings.slip_probability
    w.wind_drift_prob = 0.15
    tb = w.temp_blocks
    tb.prob_per_step, tb.max_active, tb.duration = TEMP_BLOCK_PROB_PER_STEP, TEMP_BLOCK_MAX_ACTIVE, TEMP_BLOCK_DURATION
    tb.reset()
    w.clear_cache()


def simulate_records(ctx: Context, n_runs: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    s = ctx.settings
    nodes = [ctx.world.start, *ctx.customers]
    plain = CostModel(ctx.world)
    no_wind = CostModel(ctx.world, wind_aware=False)
    records = []
    for i in range(n_runs):
        slot = int(rng.integers(0, s.horizon_slots))
        cond = Conditions(
            rain=bool(rng.random() < BASE_RATES["Weather"]),
            rush=(slot + 1) in s.rush_hour_slots,
            roadworks=bool(rng.random() < BASE_RATES["Roadworks"]),
            sensor_outage=bool(rng.random() < BASE_RATES["SensorOutage"]),
        )
        a, b = (nodes[j] for j in rng.choice(len(nodes), 2, replace=False))
        corridor = ctx.corridor_of_cell[b]
        apply_conditions(ctx, cond, ctx.segment(corridor), t0=0, seed=int(rng.integers(1 << 30)))
        expected = ctx.calibration["slip_factor"] * plain.cost(a, b)
        model = no_wind if cond.sensor_outage else plain
        leg = drive_leg(ctx.world, model, a, b, rng, sensor_outage=cond.sensor_outage)
        restore_world(ctx)
        blocked = leg.closures_seen
        records.append({
            **{k: int(v) for k, v in asdict(cond).items()},
            "congestion": int(blocked >= CONGESTION_THRESHOLD),
            "delay": int((not leg.reached) or leg.cost > DELAY_THRESHOLD * expected),
            "corridor": corridor, "slot": slot, "cost": round(leg.cost, 2),
            "expected": round(expected, 2), "blocked": blocked, "reached": leg.reached,
        })
    return records
