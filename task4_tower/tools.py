"""Task 4: the control tower and the four tools the LLM dispatcher may call.

plan_route   asks the OEL planner (A* with our twist_mst heuristic) for a route through stops
simulate     runs today's simulated day for some slots and reports what happened
reschedule   runs the CSP (Task 2) again for today's parcels after a disruption
query_risk   asks the Bayesian network (Task 3) for P(delay) in a corridor

Stops are the customers, numbered 1..24; stops 1-6 are the six OEL delivery stops.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from project.api import CostModel, plan
from project.city import CORRIDORS
from project.context import Context
from task2_csp.backtracking import solve_backtracking
from task2_csp.min_conflicts import solve_min_conflicts
from task2_csp.model import CSPInstance
from task3_risk.inference import delay_given
from task3_risk.risk import corridor_evidence, risk_model
from task4_tower.day import Day

REASONS = ("road_closure", "depot_outage", "rival_swarm", "vehicle_breakdown", "rush_parcel", "other")


class PlanRouteArgs(BaseModel):
    thought: str = Field("", description="Your reasoning for this call.")
    stop_order: list[int] = Field(description="Stops to visit, in this order (stop numbers as the user wrote them).")
    van: int = Field(1, description="Van number, 1 to fleet size.")
    risk_aware: bool = Field(True, description="Use risk-aware costs from the Bayesian network.")


class SimulateArgs(BaseModel):
    thought: str = Field("", description="Your reasoning for this call.")
    slots: int = Field(description="How many time slots of today to simulate, from the start of the day.")
    config: Literal["C0", "C1", "C2"] | str = Field("C2", description="C0 planner only, C1 +CSP, C2 +risk-aware costs.")


class RescheduleArgs(BaseModel):
    thought: str = Field("", description="Your reasoning for this call.")
    reason: str = Field(description=f"One of {', '.join(REASONS)}.")
    from_slot: int = Field(1, description="First slot that may still be planned (1-based).")
    closed_corridor: str | None = Field(None, description="Corridor whose main road is closed: north, east, south or west.")
    depot_outage_slots: list[int] | None = Field(None, description="Slots (1-based) in which the depot cannot load vans.")
    broken_van: int | None = Field(None, description="Van number that broke down.")


class QueryRiskArgs(BaseModel):
    thought: str = Field("", description="Your reasoning for this call.")
    corridor: str = Field(description="north, east, south or west.")
    rain: bool | None = Field(None, description="True if it rains, False if dry, null if unknown.")
    rush_hour: bool | None = Field(None, description="True in rush hour, False outside, null if unknown.")
    roadworks: bool | None = Field(None, description="True if roadworks are announced there, null if unknown.")


class ControlTower:
    """Today's state and the four tools."""

    def __init__(self, ctx: Context, bn, day_seed: int | None = None) -> None:
        self.ctx, self.bn = ctx, bn
        self.day_seed = ctx.settings.seed + 9000 if day_seed is None else day_seed
        self.day = Day(ctx, bn, "C2", self.day_seed)  # today's parcels (not run until simulate is called)
        self.parcels = list(self.day.parcels.values())
        self.last_schedule: dict[int, tuple[int, int]] | None = None

    # ---------------------------------------------------------------- tools
    def plan_route(self, stop_order: list[int], van: int = 1, risk_aware: bool = True) -> dict[str, Any]:
        cells = [self.ctx.customers[i - 1] for i in stop_order]
        if risk_aware:
            model, risk = risk_model(self.ctx, self.bn, rain=self.day.rain, rush=False, roadworks_corridors=self.day.roadworks)
        else:
            model, risk = CostModel(self.ctx.world), None
        pos, legs, path = self.ctx.world.start, [], [self.ctx.world.start]
        for stop, cell in zip(stop_order, cells):  # the order is kept: one OEL search per leg
            r = plan(pos, [cell], model)
            legs.append({"stop": stop, "cell": cell, "cost": round(r.cost, 2), "steps": r.steps, "found": r.found})
            path += r.path[1:]
            pos = cell
        plain = CostModel(self.ctx.world)
        return {"van": van, "stop_order": stop_order, "risk_aware": risk_aware, "found": all(l["found"] for l in legs),
                "legs": legs, "route_cost": round(sum(l["cost"] for l in legs), 2),
                "plain_cost_of_route": round(plain.path_cost(path), 2), "steps": len(path) - 1,
                "corridor_risk": {CORRIDORS[k]: round(v, 3) for k, v in risk.items()} if risk else None,
                "path": path}

    def simulate(self, slots: int, config: str = "C2") -> dict[str, Any]:
        day = Day(self.ctx, self.bn, config, self.day_seed)
        m = day.run(until_slot=slots)
        due = [p for p in day.parcels.values() if p.window[1] < slots]
        return {"config": config, "slots": slots, "parcels_today": m["parcels"], "delivered_so_far": m["delivered"],
                "due_so_far": len(due), "on_time_so_far": m["on_time"], "route_cost_so_far": m["total_cost"],
                "interceptions": m["interceptions"], "rain": m["rain"],
                "roadworks": [CORRIDORS[k] for k in m["roadworks_corridors"]],
                "events": [e["event"] for e in m["events"]]}

    def reschedule(self, reason: str, from_slot: int = 1, closed_corridor: str | None = None,
                   depot_outage_slots: list[int] | None = None, broken_van: int | None = None) -> dict[str, Any]:
        s = self.ctx.settings
        closed = self.ctx.segment(CORRIDORS.index(closed_corridor)) if closed_corridor else []
        tm = self.ctx.time_model(CostModel(self.ctx.world, closed=closed), rain=self.day.rain)
        first = from_slot - 1
        bays = {sl: 0 for sl in [x - 1 for x in depot_outage_slots or []]}
        unavailable = {(broken_van - 1, sl) for sl in range(s.horizon_slots + 2)} if broken_van else set()
        parcels = []
        for p in self.parcels:
            lo, hi = max(p.window[0], first), p.window[1]
            if hi < lo:
                lo, hi = first, min(first + s.time_window_width_slots - 1, s.horizon_slots + 1)
            parcels.append(type(p)(p.pid, p.cell, (lo, hi), p.kind))
        inst = CSPInstance(parcels, s, tm, unavailable=unavailable, bays=bays, first_slot=first)
        for i, p in enumerate(parcels):  # stretch windows that have no usable slot left
            hi = p.window[1]
            while not inst.domains[p.pid] and hi < s.horizon_slots + 1:
                hi += 1
                parcels[i] = type(p)(p.pid, p.cell, (p.window[0], hi), p.kind)
                inst.by_id[p.pid] = parcels[i]
                inst.domains[p.pid] = inst.unary_domain(parcels[i])
        res = solve_backtracking(inst, time_limit_s=2.0)
        if res.status != "solved":
            res = solve_min_conflicts(inst, seed=self.day_seed, time_limit_s=2.0)
        moved = None
        if self.last_schedule is not None:
            moved = sum(self.last_schedule.get(pid) != val for pid, val in res.assignment.items())
        self.last_schedule = dict(res.assignment)
        per_slot: dict[int, int] = {}
        for _, sl in res.assignment.values():
            per_slot[sl + 1] = per_slot.get(sl + 1, 0) + 1
        return {"reason": reason, "solver": res.method, "status": res.status, "parcels": len(parcels),
                "assignments_tried": res.assignments_tried, "runtime_ms": res.runtime_ms,
                "parcels_moved_since_last_schedule": moved, "parcels_per_slot": dict(sorted(per_slot.items()))}

    def query_risk(self, corridor: str, rain: bool | None = None, rush_hour: bool | None = None,
                   roadworks: bool | None = None) -> dict[str, Any]:
        ev = corridor_evidence(rain, rush_hour, roadworks)
        p = delay_given(self.bn, ev)
        lam = self.ctx.settings.risk_lambda
        return {"corridor": corridor, "evidence": ev, "p_delay": round(p, 4),
                "cost_multiplier": round(1 + lam * p, 4), "risk_lambda": lam}

    # ---------------------------------------------------------------- plumbing
    def execute(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        return getattr(self, tool)(**args)

    def langchain_tools(self) -> list[StructuredTool]:
        specs = (
            (self.plan_route, PlanRouteArgs, "Plan a route for one van through stops in a given order with the OEL A* planner."),
            (self.simulate, SimulateArgs, "Simulate today's deliveries for a number of slots and report deliveries, cost and interceptions."),
            (self.reschedule, RescheduleArgs, "Make a new schedule (which van delivers which parcel in which slot) with the CSP after a disruption."),
            (self.query_risk, QueryRiskArgs, "Ask the Bayesian network how likely a delay is in a corridor under given conditions."),
        )
        return [StructuredTool(name=fn.__name__, func=fn, description=text, args_schema=schema) for fn, schema, text in specs]
