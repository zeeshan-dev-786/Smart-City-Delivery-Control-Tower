"""Task 3: risk-aware costs. Every road cell's cost c becomes c * (1 + lambda * P(delay)).

P(delay) is asked from the network for the corridor the cell lies in, with what the control
tower knows there: the day's weather, whether the slot is a rush-hour slot, and whether roadworks
(or a road_closure disruption) are announced in that corridor. Unknown causes are left out of the
evidence, so the network averages over them.
"""

from __future__ import annotations

import numpy as np

from project.api import CostModel, plan
from project.city import CORRIDORS
from project.context import Context
from task3_risk.inference import delay_given


def corridor_evidence(rain: bool | None, rush: bool | None, roadworks: bool | None) -> dict:
    ev = {}
    if rain is not None:
        ev["Weather"] = "rain" if rain else "clear"
    if rush is not None:
        ev["RushHour"] = "yes" if rush else "no"
    if roadworks is not None:
        ev["Roadworks"] = "yes" if roadworks else "no"
    return ev


def corridor_risk(bn, rain: bool | None, rush: bool | None, roadworks_corridors: set[int]) -> dict[int, float]:
    """P(delay) per corridor. A corridor without announced roadworks counts as 'no roadworks'."""
    return {k: delay_given(bn, corridor_evidence(rain, rush, k in roadworks_corridors)) for k in range(4)}


def risk_multipliers(ctx: Context, risk: dict[int, float], lam: float | None = None) -> dict:
    lam = ctx.settings.risk_lambda if lam is None else lam
    return {cell: 1.0 + lam * risk[k] for cell, k in ctx.corridor_of_cell.items()}


def risk_model(ctx: Context, bn, rain=False, rush=False, roadworks_corridors=frozenset(), closed=(), lam=None) -> tuple[CostModel, dict]:
    risk = corridor_risk(bn, rain, rush, set(roadworks_corridors))
    return CostModel(ctx.world, risk_multipliers(ctx, risk, lam), closed=closed), risk


def find_route_change(ctx: Context, bn) -> dict | None:
    """Search for a leg whose A* route changes once roadworks in one corridor raise its risk."""
    plain = CostModel(ctx.world)
    nodes = [ctx.world.start, *ctx.customers]
    best = None
    for k in range(4):
        risky, risk = risk_model(ctx, bn, rain=False, rush=False, roadworks_corridors={k})
        for a in nodes:
            for b in nodes:
                if a == b or ctx.corridor_of_cell[b] == k or ctx.corridor_of_cell[a] == k:
                    continue  # the interesting case: a route that merely passes through the risky corridor
                r0, r1 = plan(a, [b], plain), plan(a, [b], risky)
                if r0.path == r1.path:
                    continue
                cells0 = sum(ctx.corridor_of_cell[c] == k for c in r0.path)
                cells1 = sum(ctx.corridor_of_cell[c] == k for c in r1.path)
                gain = cells0 - cells1
                if gain > 0 and (best is None or gain > best["risky_cells_avoided"]):
                    best = {
                        "corridor": CORRIDORS[k], "corridor_index": k, "start": a, "goal": b,
                        "corridor_risk": risk,
                        "plain_route": r0.path, "risk_route": r1.path,
                        "plain_route_plain_cost": round(r0.cost, 2),
                        "risk_route_plain_cost": round(plain.path_cost(r1.path), 2),
                        "plain_route_risk_cost": round(risky.path_cost(r0.path), 2),
                        "risk_route_risk_cost": round(r1.cost, 2),
                        "cells_in_risky_corridor": [cells0, cells1],
                        "risky_cells_avoided": gain,
                    }
    return best


def evaluate_route_change(ctx: Context, bn, example: dict, n: int, seed: int) -> dict:
    """Drive the example leg n times with real roadworks in the risky corridor, once per route choice."""
    from experiments.stats import mean_ci_95
    from project.legsim import drive_leg
    from task3_risk.simulator import Conditions, apply_conditions, restore_world

    k = example["corridor_index"]
    plain = CostModel(ctx.world)
    risky, _ = risk_model(ctx, bn, roadworks_corridors={k})
    a, b = tuple(example["start"]), tuple(example["goal"])
    costs = {"plain": [], "risk_aware": []}
    for i in range(n):
        for name, model in (("plain", plain), ("risk_aware", risky)):
            rng = np.random.default_rng(seed + i)  # the same random numbers for both choices
            apply_conditions(ctx, Conditions(roadworks=True), ctx.segment(k), t0=0, seed=seed + i)
            costs[name].append(drive_leg(ctx.world, model, a, b, rng).cost)
            restore_world(ctx)
    diff = [x - y for x, y in zip(costs["plain"], costs["risk_aware"])]
    return {"n": n, "plain": mean_ci_95(costs["plain"]), "risk_aware": mean_ci_95(costs["risk_aware"]),
            "plain_minus_risk_aware": mean_ci_95(diff)}
