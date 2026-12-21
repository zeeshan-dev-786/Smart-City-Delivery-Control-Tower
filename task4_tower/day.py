"""Task 4: one simulated day of the delivery company (the control tower's daily loop).

Morning
  * the day's situation is drawn: rain or not, roadworks announced in some corridors (only the
    corridor is announced, not the streets), sensor outages on some vans, the parcels;
  * the schedule is made: C0 by a simple first-come rule, C1 and C2 by the CSP (Task 2).
During the day (time runs in the same units as planning cost; one slot = slot_length units)
  * every van drives its trips with the OEL engine: slips, wind, temporary closures (many more in
    rush-hour slots) and the announced roadworks, which it only sees when they are close;
  * routes use plain costs (C0, C1) or risk-aware costs from the Bayesian network (C2, Task 3);
  * the rival hunts the nearest van; near a van both play the 7x7 window game (Task 1);
  * when a disruption of the instance happens, C1 and C2 schedule the remaining parcels again.
Evening
  * on-time rate, total route cost and interceptions are measured.

All three configurations see exactly the same day for the same seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Any

import numpy as np

from config.settings import RIVAL_ALERT_DISTANCE, TEMP_BLOCK_DURATION, TEMP_BLOCK_MAX_ACTIVE, TEMP_BLOCK_PROB_PER_STEP
from environment.rival import rival_target
from environment.slip_simulator import simulate_stochastic_step
from environment.transitions import WAIT_ACTION, get_legal_actions
from part_c.alpha_beta import alpha_beta_search
from part_c.evaluation import load_tuned_weights, manhattan
from part_c.game_state import GameState
from project.api import CostModel, RouteTimeModel, plan
from project.city import Parcel, TimeModel, generate_parcels
from project.context import Context
from project.legsim import next_action, route_ahead
from project.settings import Disruption
from task1_rival.window import fits, make_window
from task2_csp.backtracking import solve_backtracking
from task2_csp.min_conflicts import solve_min_conflicts
from task2_csp.model import CSPInstance
from task3_risk.risk import corridor_risk, risk_multipliers

Cell = tuple[int, int]
CONFIGS = ("C0", "C1", "C2")
TICK = 4.0              # one clock tick for closures and the rival = 4 time units
P_RAIN, P_ROADWORKS, P_SENSOR_OUTAGE = 0.30, 0.20, 0.10


@dataclass
class Trip:
    van: int
    slot: int | None            # planned slot (None for C0: as soon as possible)
    parcels: list[int]
    order: list[Cell] = field(default_factory=list)


@dataclass
class Van:
    idx: int
    pos: Cell
    time: float = 0.0
    queue: list[Trip] = field(default_factory=list)
    trip: Trip | None = None
    stops_left: list[Cell] = field(default_factory=list)
    sensor_outage: bool = False
    broken: bool = False
    cost: float = 0.0
    path: list[tuple[float, Cell]] = field(default_factory=list)


class Day:
    def __init__(self, ctx: Context, bn, config: str, day_seed: int,
                 disruptions: tuple[Disruption, ...] | None = None, record: bool = False) -> None:
        assert config in CONFIGS
        self.ctx, self.bn, self.config, self.seed, self.record = ctx, bn, config, day_seed, record
        s = self.s = ctx.settings
        self.L = s.slot_length
        self.disruptions = tuple(sorted(s.disruptions if disruptions is None else disruptions, key=lambda d: d.slot))
        rng = np.random.default_rng(day_seed)  # the day itself: identical for C0, C1, C2
        self.rain = bool(rng.random() < P_RAIN)
        self.roadworks = {k for k in range(4) if rng.random() < P_ROADWORKS}
        self.van_outage = [bool(rng.random() < P_SENSOR_OUTAGE) for _ in range(s.fleet_size)]
        self.parcels: dict[int, Parcel] = {p.pid: p for p in generate_parcels(s, ctx.customers, ctx.tm, s.parcels_per_day, day_seed)[0]}
        self.move_rng = np.random.default_rng(day_seed + 1)   # slips and wind
        self.block_seed = day_seed + 2                        # temporary closures
        self.rival_rng = np.random.default_rng(day_seed + 3)
        self.weights = load_tuned_weights()

        self.vans = [Van(i, ctx.world.start, sensor_outage=self.van_outage[i]) for i in range(s.fleet_size)]
        self.closed: set[Cell] = set()                      # announced closures (road_closure disruption)
        self.roadwork_cells = {c for k in self.roadworks for c in ctx.segment(k)}
        self.delivered: dict[int, float] = {}
        self.on_board: dict[int, int] = {}                   # parcel -> van, while on a trip
        self.loads: dict[int, int] = {}                      # slot -> vans loaded in that slot
        self.outage_slots: set[int] = set()
        self.extra_rival_moves: dict[int, int] = {}          # slot -> rival moves per tick (swarm)
        self.events: list[dict] = []
        self.rival: Cell | None = None
        self.rival_path: list[tuple[float, Cell]] = []
        self.stats: dict[str, Any] = {"interceptions": 0, "replans": {"slip": 0, "wind": 0, "closure": 0, "rival": 0},
                                      "reschedules": 0, "schedules": [], "depot_waits": 0, "game_moves": 0}
        self._models: dict[Any, CostModel] = {}
        self._seen: dict[int, set] = {}
        self.sleeping: set[int] = set()
        self.heap: list[tuple[float, int, str, int]] = []
        self.seq = 0

    # ------------------------------------------------------------------ helpers
    def slot_at(self, t: float) -> int:
        return int(t // self.L)

    def log(self, t: float, kind: str, **info) -> None:
        self.events.append({"t": round(t, 1), "slot": self.slot_at(t) + 1, "event": kind, **info})

    def risk(self, t: float) -> dict[int, float]:
        rush = (self.slot_at(t) + 1) in self.s.rush_hour_slots
        return corridor_risk(self.bn, self.rain, rush, self.roadworks | self.closure_corridors)

    @property
    def closure_corridors(self) -> set[int]:
        return {self.ctx.corridor_of_cell[c] for c in self.closed}

    def model(self, t: float, van: Van | None = None) -> CostModel:
        """Route costs: plain for C0/C1, risk-aware for C2; announced closures always included."""
        rush = (self.slot_at(t) + 1) in self.s.rush_hour_slots
        wind = not (van and van.sensor_outage)
        key = (self.config == "C2" and rush, frozenset(self.closed), wind)
        if key not in self._models:
            mult = risk_multipliers(self.ctx, self.risk(t)) if self.config == "C2" else None
            self._models[key] = CostModel(self.ctx.world, mult, closed=self.closed, wind_aware=wind)
        return self._models[key]

    def time_model(self, t: float) -> TimeModel:
        """C2 times the risk-aware routes by their real (plain) cost; C0/C1 use plain routes."""
        m = self.model(t)
        return self.ctx.time_model(RouteTimeModel(m) if self.config == "C2" else m, rain=self.rain)

    # ------------------------------------------------------------------ world set-up
    def _prepare_world(self) -> None:
        w = self.ctx.world
        w.slip_probability = self.s.slip_probability + (0.10 if self.rain else 0.0)
        w.wind_drift_prob = 0.25 if self.rain else 0.15
        w.temp_blocks.reset(seed=self.block_seed)
        w.temp_blocks.excluded_cells = {w.start, *self.ctx.customers}
        w.temp_blocks.set_excluded(w.temp_blocks.excluded_cells)
        for c in self.roadwork_cells:
            w.temp_blocks.active_blocks[c] = 10**9
        w.clear_cache()
        self._set_rush(False)

    def _set_rush(self, rush: bool) -> None:
        tb = self.ctx.world.temp_blocks
        tb.prob_per_step = TEMP_BLOCK_PROB_PER_STEP + (0.55 if rush else 0.0) + (0.10 if self.rain else 0.0)
        permanent = sum(1 for e in tb.active_blocks.values() if e >= 10**9)  # roadworks and closures
        tb.max_active = TEMP_BLOCK_MAX_ACTIVE + (12 if rush else 0) + (2 if self.rain else 0) + permanent
        tb.duration = TEMP_BLOCK_DURATION + (5 if rush else 0)

    def _restore_world(self) -> None:
        from task3_risk.simulator import restore_world
        w = self.ctx.world
        w.temp_blocks.set_excluded(set(w.delivery_stops) | {w.start})
        restore_world(self.ctx)

    # ------------------------------------------------------------------ scheduling
    def schedule(self, t: float, reason: str) -> None:
        if self.config == "C0":
            self._schedule_greedy(t)
        else:
            self._schedule_csp(t, reason)

    def _pending(self) -> list[Parcel]:
        return [p for pid, p in self.parcels.items() if pid not in self.delivered and pid not in self.on_board]

    def _schedule_greedy(self, t: float) -> None:
        """C0, the OEL planner only: no schedule. Parcels are handed out in the order they arrived
        (parcel id); each van in turn takes the next parcels it can carry, up to a full load, and
        drives them as soon as it is back at the depot. Time windows are not looked at."""
        for v in self.vans:
            v.queue = []
        todo = sorted(self._pending(), key=lambda p: p.pid)
        vans = [v for v in self.vans if not v.broken]
        i = 0
        while todo and vans:
            van = vans[i % len(vans)]
            caps = self.s.vehicle_capabilities[van.idx]
            load = [p for p in todo if p.kind in caps][: self.s.vehicle_capacity]
            if not load and all(not [p for p in todo if p.kind in self.s.vehicle_capabilities[v.idx]] for v in vans):
                break
            for p in load:
                todo.remove(p)
            if load:
                van.queue.append(Trip(van.idx, None, [p.pid for p in load]))
            i += 1

    def _schedule_csp(self, t: float, reason: str) -> None:
        s = self.s
        first = self.slot_at(t) if t <= self.slot_at(t) * self.L + 1e-6 else self.slot_at(t) + 1
        last = s.horizon_slots + 1  # two overtime slots for late parcels
        parcels = []
        for p in self._pending():
            lo, hi = max(p.window[0], first), p.window[1]
            if hi < lo:  # window already over: deliver as early as possible (it will be late)
                lo, hi = first, min(first + s.time_window_width_slots - 1, last)
            parcels.append(Parcel(p.pid, p.cell, (lo, hi), p.kind))
        unavailable = {(v.idx, sl) for v in self.vans if v.broken for sl in range(last + 1)}
        unavailable |= {(v.idx, first) for v in self.vans if v.trip is not None}  # busy right now
        bays = {sl: (0 if sl in self.outage_slots else s.charging_bays) for sl in range(last + 1)}
        for sl, n in self.loads.items():
            bays[sl] = max(0, bays.get(sl, s.charging_bays) - n)
        tm = self.time_model(t)
        inst = CSPInstance(parcels, s, tm, unavailable=unavailable, bays=bays, first_slot=first)
        # A parcel whose window has no usable (van, slot) left, e.g. it lies inside a depot outage,
        # gets its window stretched to the next open slots: it will be late, but it is delivered.
        for i, p in enumerate(parcels):
            hi = p.window[1]
            while not inst.domains[p.pid] and hi < last:
                hi += 1
                parcels[i] = Parcel(p.pid, p.cell, (p.window[0], hi), p.kind)
                inst.by_id[p.pid] = parcels[i]
                inst.domains[p.pid] = inst.unary_domain(parcels[i])
        res = solve_backtracking(inst, use_fc=True, use_mrv=True, time_limit_s=2.0)
        if res.status != "solved":
            mc = solve_min_conflicts(inst, seed=self.seed, time_limit_s=2.0, max_steps=2000, restarts=2)
            res = mc if mc.assignment else res
        assignment = dict(res.assignment)
        for p in parcels:  # a parcel nobody could take goes on the first van able to carry it, last slot
            if p.pid not in assignment:
                v = next(v.idx for v in self.vans if p.kind in s.vehicle_capabilities[v.idx] and not v.broken)
                assignment[p.pid] = (v, last)
        trips: dict[tuple[int, int], list[int]] = {}
        for pid, val in assignment.items():
            trips.setdefault(val, []).append(pid)
        for v in self.vans:
            v.queue = [Trip(v.idx, sl, pids) for (vv, sl), pids in sorted(trips.items(), key=lambda kv: kv[0][1]) if vv == v.idx]
        self.stats["schedules"].append({"t": round(t, 1), "reason": reason, "method": res.method, "status": res.status,
                                        "parcels": len(parcels), "assignments_tried": res.assignments_tried,
                                        "runtime_ms": res.runtime_ms})

    # ------------------------------------------------------------------ disruptions
    def _disrupt(self, d: Disruption, t: float) -> None:
        s = self.s
        if d.type == "road_closure":
            cells = self.ctx.segment(d.target)
            self.closed |= set(cells)
            for c in cells:
                self.ctx.world.temp_blocks.active_blocks[c] = 10**9
            self.log(t, "road_closure", corridor=d.target % 4, cells=cells)
        elif d.type == "depot_outage":
            first = self.slot_at(t)
            self.outage_slots |= set(range(first, first + d.target))
            self.log(t, "depot_outage", slots=[x + 1 for x in range(first, first + d.target)])
        elif d.type == "rival_swarm":
            self.extra_rival_moves[self.slot_at(t)] = d.target
            self.log(t, "rival_swarm", moves_per_tick=d.target)
        elif d.type == "vehicle_breakdown":
            van = self.vans[d.target % s.fleet_size]
            van.broken = True
            lost = list(van.trip.parcels) if van.trip else []
            for pid in lost:
                self.on_board.pop(pid, None)  # these parcels go back to the pending list
            van.trip, van.queue, van.stops_left = None, [], []
            self.log(t, "vehicle_breakdown", van=van.idx + 1, parcels_back=len(lost))
        elif d.type == "rush_parcel":
            rng = np.random.default_rng(self.seed + 99)
            first = self.slot_at(t)
            for _ in range(d.target):
                pid = max(self.parcels) + 1
                cell = self.ctx.customers[int(rng.integers(len(self.ctx.customers)))]
                hi = min(first + s.time_window_width_slots - 1, s.horizon_slots - 1)
                self.parcels[pid] = Parcel(pid, cell, (first, max(first, hi)), "standard")
            self.log(t, "rush_parcel", parcels=d.target)
        self.stats["reschedules"] += self.config != "C0"
        if self.config == "C0" and d.type not in ("vehicle_breakdown", "rush_parcel"):
            return  # C0 never schedules again; it only drives around new closures
        self.schedule(t, d.type)
        self._wake(t)

    # ------------------------------------------------------------------ the loop
    def run(self, until_slot: int | None = None) -> dict[str, Any]:
        """Run the day (or only its first ``until_slot`` slots) and return the measurements."""
        self._prepare_world()
        try:
            return self._run(until_slot)
        finally:
            self._restore_world()

    def _run(self, until_slot: int | None) -> dict[str, Any]:
        s, w = self.s, self.ctx.world
        self.schedule(0.0, "morning")
        self.rival = self._spawn_rival()
        end = (s.horizon_slots + 2) * self.L if until_slot is None else until_slot * self.L
        self.until = end
        for v in self.vans:
            self._push(0.0, "van", v.idx)
        self._push(0.0, "rival", 0)
        for i, d in enumerate(self.disruptions):
            self._push((d.slot - 1) * self.L, "disruption", i)
        for sl in range(s.horizon_slots + 2):
            self._push(sl * self.L, "slot", sl)
        tick = 0
        while self.heap:
            t, _, kind, idx = heapq.heappop(self.heap)
            if t > end:
                break
            while tick <= int(t // TICK):  # closures open and close with the clock
                w.temp_blocks.step(tick)
                tick += 1
            if kind == "slot":
                self._set_rush((idx + 1) in s.rush_hour_slots)
                if self.rival is None:
                    self.rival = self._spawn_rival()
            elif kind == "disruption":
                self._disrupt(self.disruptions[idx], t)
            elif kind == "rival":
                wait = 2.0 * s.rival_slowdown
                if self.rival is not None and self._active_vans():
                    for _ in range(self.extra_rival_moves.get(self.slot_at(t), 1)):  # a swarm moves more
                        if self.rival is not None:
                            self._rival_move(t, int(t // TICK))
                    if self.rival is not None:
                        wait = s.rival_slowdown * float(w.cost_map[self.rival])
                self._push(t + wait, "rival", 0)
            else:
                nxt = self._van_event(self.vans[idx], t, int(t // TICK))
                if nxt is None:
                    self.sleeping.add(idx)
                else:
                    self._push(nxt, "van", idx)
            if not self._active_vans() and not self._pending() and not any(v.queue for v in self.vans):
                break
        return self.metrics()

    def _wake(self, t: float) -> None:
        """Vans that had nothing left to do may have new trips after a reschedule."""
        for idx in sorted(self.sleeping):
            self._push(t, "van", idx)
        self.sleeping.clear()

    def _push(self, t: float, kind: str, idx: int) -> None:
        self.seq += 1
        heapq.heappush(self.heap, (t, self.seq, kind, idx))

    def _active_vans(self) -> list[Van]:
        return [v for v in self.vans if v.trip is not None and not v.broken]

    def _van_event(self, van: Van, t: float, tick: int) -> float | None:
        """One decision of one van; returns the time of its next decision (None = finished)."""
        if van.broken:
            return None
        if van.time > t:  # held up (e.g. caught by the rival)
            return van.time
        if van.trip is None:
            return self._start_trip(van, t)
        goal = van.stops_left[0]
        if van.pos == goal:
            return self._arrive(van, t)
        act = self._choose(van, t, tick, goal)
        before = van.pos
        out = simulate_stochastic_step(self.ctx.world, van.pos, act, tick, self.move_rng)
        van.pos = out.actual_pos
        van.cost += out.step_cost
        if self.record:
            van.path.append((round(t, 1), van.pos))
        intended = (before[0] + act[0], before[1] + act[1])
        if act != WAIT_ACTION and van.pos != intended:
            self.stats["replans"]["slip" if out.slipped else "wind"] += 1
        self._check_interception(van, t)
        return max(t + max(out.step_cost, 1.0), van.time)

    def _choose(self, van: Van, t: float, tick: int, goal: Cell) -> Cell:
        w = self.ctx.world
        if self.rival and manhattan(van.pos, self.rival) <= RIVAL_ALERT_DISTANCE and fits(w, van.pos, self.rival):
            self.stats["replans"]["rival"] += 1
            self.stats["game_moves"] += 1
            act = self._window_move(van.pos, self.rival, goal, tick, True)
            if act is not None:
                return act
        model = self.model(t, van)
        live = {c for c, e in w.temp_blocks.active_blocks.items() if e > tick}
        known = live if not van.sensor_outage else (live & {(van.pos[0] + d[0], van.pos[1] + d[1]) for d in ((0, 1), (1, 0), (0, -1), (-1, 0))})
        ahead = route_ahead(model, van.pos, goal, 8)
        blocking = frozenset(known & set(ahead))
        if blocking:
            if not blocking <= self._seen.setdefault(van.idx, set()):
                self.stats["replans"]["closure"] += 1  # a new closure on the route: plan around it
                self._seen[van.idx] |= blocking
            model = model.with_changes(closed=model.closed | known)
        act = next_action(model, van.pos, goal)
        return act if act is not None else WAIT_ACTION

    def _window_move(self, van_pos: Cell, rival_pos: Cell, goal: Cell, tick: int, van_turn: bool) -> Cell | None:
        view = make_window(self.ctx.world, van_pos, rival_pos)
        view.delivery_stops = (goal,)
        state = GameState(van_pos, rival_pos, 0, van_turn, tick, 50)
        act, _, _ = alpha_beta_search(view, state, self.ctx.world.adversary_depth, self.weights)
        return act

    def _start_trip(self, van: Van, t: float) -> float | None:
        if not van.queue:
            return None
        trip = van.queue[0]
        start = t if trip.slot is None else max(t, trip.slot * self.L)
        if start > t:
            return start
        slot = self.slot_at(t)
        if slot in self.outage_slots or self.loads.get(slot, 0) >= self.s.charging_bays:
            self.stats["depot_waits"] += 1
            return (slot + 1) * self.L  # no free bay: wait for the next slot
        van.queue.pop(0)
        cells = [self.parcels[p].cell for p in trip.parcels]
        if self.config == "C0":  # the OEL planner: A* through all stops of the load
            route = plan(self.ctx.world.start, cells, self.model(t, van))
            order = list(dict.fromkeys(c for c in route.path if c in set(cells)))
            order += [c for c in dict.fromkeys(cells) if c not in order]
        else:
            _, order = self.time_model(t).trip(cells)
        trip.order = list(order)
        van.trip, van.stops_left = trip, [*order, self.ctx.world.start]
        for p in trip.parcels:
            self.on_board[p] = van.idx
        self.loads[slot] = self.loads.get(slot, 0) + 1
        return t + 1.0  # loading takes one time unit

    def _arrive(self, van: Van, t: float) -> float:
        cell = van.stops_left.pop(0)
        if not van.stops_left:  # back at the depot: the trip is over
            van.trip = None
            return t
        for pid in [p for p in van.trip.parcels if self.parcels[p].cell == cell and p not in self.delivered]:
            open_at = self.parcels[pid].window[0] * self.L
            t = max(t, open_at)  # a van that is early waits for the window to open
            self.delivered[pid] = t
            self.on_board.pop(pid, None)
        return t

    def _rival_move(self, t: float, tick: int) -> None:
        w = self.ctx.world
        vans = self._active_vans()
        target_van = min(vans, key=lambda v: (manhattan(v.pos, self.rival), v.idx))
        goal = target_van.stops_left[0] if target_van.stops_left else w.start
        if manhattan(target_van.pos, self.rival) <= RIVAL_ALERT_DISTANCE and fits(w, target_van.pos, self.rival):
            act = self._window_move(target_van.pos, self.rival, goal, tick, False)
        else:
            target = rival_target(w.adversary_type, target_van.pos, goal)
            if not w.is_traversable(target):
                target = target_van.pos
            dist = w.road_distance(target)
            act, best = None, None
            for a in get_legal_actions(w, self.rival, at_time=tick, include_wait=False):
                nxt = (self.rival[0] + a[0], self.rival[1] + a[1])
                key = (dist.get(nxt, float("inf")), manhattan(nxt, target_van.pos))
                if best is None or key < best:
                    act, best = a, key
        if act is not None and act != WAIT_ACTION:
            self.rival = (self.rival[0] + act[0], self.rival[1] + act[1])
        if self.record:
            self.rival_path.append((round(t, 1), self.rival))
        for v in vans:
            self._check_interception(v, t)

    def _spawn_rival(self) -> Cell:
        """6 to 14 cells from the depot, on a cell from which the whole road network can be reached
        (the OEL spawn rule alone can put the rival in a one-way pocket it can never leave)."""
        w = self.ctx.world
        back = self.ctx.model.table_to(w.start)
        pool = [c for c in back if c != w.start and c not in self.ctx.customers
                and 6 <= manhattan(c, w.start) <= 14 and self.ctx.model.cost(w.start, c) < float("inf")]
        away = [c for c in pool if all(manhattan(c, v.pos) >= 8 for v in self.vans)]
        pool = away or pool
        return pool[int(self.rival_rng.integers(len(pool)))]

    def _check_interception(self, van: Van, t: float) -> None:
        if self.rival is not None and van.trip is not None and van.pos == self.rival and van.pos != self.ctx.world.start:
            self.stats["interceptions"] += 1
            van.time = t + self.s.interception_delay
            self.log(t, "interception", van=van.idx + 1, cell=van.pos)
            self.rival = None  # the rival leaves after a catch and comes back at the next slot

    # ------------------------------------------------------------------ results
    def metrics(self) -> dict[str, Any]:
        on_time = sum(1 for pid, tt in self.delivered.items() if tt <= (self.parcels[pid].window[1] + 1) * self.L + 1e-6)
        n = len(self.parcels)
        lateness = [max(0.0, tt - (self.parcels[pid].window[1] + 1) * self.L) for pid, tt in self.delivered.items()]
        return {
            "config": self.config, "seed": self.seed, "rain": self.rain,
            "roadworks_corridors": sorted(self.roadworks), "sensor_outage_vans": [i + 1 for i, x in enumerate(self.van_outage) if x],
            "parcels": n, "delivered": len(self.delivered), "on_time": on_time,
            "on_time_rate": round(on_time / n, 4), "missed": n - len(self.delivered),
            "mean_lateness": round(float(np.mean(lateness)), 2) if lateness else 0.0,
            "total_cost": round(sum(v.cost for v in self.vans), 2),
            "interceptions": self.stats["interceptions"],
            "replans": self.stats["replans"], "reschedules": self.stats["reschedules"],
            "depot_waits": self.stats["depot_waits"], "game_moves": self.stats["game_moves"],
            "schedules": self.stats["schedules"], "events": self.events,
        }

    def replay(self) -> dict[str, Any]:
        """Paths for the dashboard (only filled when record=True)."""
        return {"vans": [{"van": v.idx + 1, "path": v.path} for v in self.vans], "rival": self.rival_path,
                "parcels": {pid: {**p.to_dict(), "delivered_at": self.delivered.get(pid)} for pid, p in self.parcels.items()}}
