"""Task 2: the fleet-scheduling CSP.

Variables   X_p for every parcel p.
Values      (van, slot) pairs.
Domains     after the unary rules (a) time window and (b) van ability (and vans or slots that
            are not available, e.g. during a depot outage or after a breakdown).
Constraints (c) capacity, (d) driving time, (e) depot bays, (f) wind reserve; see RULES.

A "trip" is what one van does in one slot: load at the depot, deliver its parcels, return.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from project.city import Parcel, TimeModel
from project.settings import ProjectSettings

Value = tuple[int, int]  # (van, slot)

RULES = {
    "a": "Time window: slot(p) lies inside p's window [first, last].",
    "b": "Special parcels: a cold-chain or fragile parcel goes only to a van that can carry it.",
    "c": "Capacity: a van's trip in one slot carries at most vehicle_capacity parcels.",
    "d": "Driving time: depot -> the trip's parcels -> depot, timed with cost(a, b) of the OEL planner "
         "(times the measured slip factor), fits in one slot.",
    "e": "Depot: at most charging_bays vans load at the depot in the same slot.",
    "f": "Wind reserve (wind_drift twist): the same trip plus the measured wind reserve still fits in one slot.",
}


@dataclass
class CSPInstance:
    parcels: list[Parcel]
    settings: ProjectSettings
    tm: TimeModel
    unavailable: set[Value] = field(default_factory=set)       # (van, slot) that cannot be used
    bays: dict[int, int] = field(default_factory=dict)          # slot -> bays (default charging_bays)
    first_slot: int = 0                                         # earliest slot (rescheduling mid-day)
    fixed: dict[int, Value] = field(default_factory=dict)       # parcels already loaded on a trip

    def __post_init__(self) -> None:
        self.by_id = {p.pid: p for p in self.parcels}
        self.domains: dict[int, list[Value]] = {p.pid: self.unary_domain(p) for p in self.parcels}

    def bays_in(self, slot: int) -> int:
        return self.bays.get(slot, self.settings.charging_bays)

    def unary_domain(self, p: Parcel) -> list[Value]:
        if p.pid in self.fixed:
            return [self.fixed[p.pid]]
        caps = self.settings.vehicle_capabilities
        lo, hi = max(p.window[0], self.first_slot), p.window[1]
        return [
            (v, s)
            for s in range(lo, hi + 1)                                   # rule (a)
            for v in range(self.settings.fleet_size)
            if p.kind in caps[v] and (v, s) not in self.unavailable      # rule (b) + availability
            and self.bays_in(s) > 0
        ]

    def domain_reduction(self) -> float:
        full = self.settings.fleet_size * self.settings.horizon_slots
        return 1.0 - sum(len(d) for d in self.domains.values()) / (full * len(self.parcels))


class Schedule:
    """A (partial) assignment kept as trips, so every rule can be checked in O(trip size)."""

    def __init__(self, inst: CSPInstance) -> None:
        self.inst = inst
        self.value: dict[int, Value] = {}
        self.trips: dict[Value, list[int]] = {}
        self.vans_in_slot: dict[int, dict[int, int]] = {}  # slot -> {van: parcels}

    def cells(self, val: Value, extra: int | None = None) -> list:
        pids = self.trips.get(val, [])
        cells = [self.inst.by_id[q].cell for q in pids]
        if extra is not None:
            cells.append(self.inst.by_id[extra].cell)
        return cells

    def violations(self, pid: int, val: Value) -> list[str]:
        """Rules that adding X_pid = val would break, given the current assignment."""
        v, s = val
        inst, broken = self.inst, []
        trip = self.trips.get(val, [])
        if len(trip) + 1 > inst.settings.vehicle_capacity:
            broken.append("c")
        cells = self.cells(val, pid)
        if not inst.tm.fits_d(cells):
            broken.append("d")
        elif not inst.tm.fits_f(cells):
            broken.append("f")
        vans = self.vans_in_slot.get(s, {})
        if v not in vans and len(vans) + 1 > inst.bays_in(s):
            broken.append("e")
        return broken

    def ok(self, pid: int, val: Value) -> bool:
        return not self.violations(pid, val)

    def assign(self, pid: int, val: Value) -> None:
        self.value[pid] = val
        self.trips.setdefault(val, []).append(pid)
        vans = self.vans_in_slot.setdefault(val[1], {})
        vans[val[0]] = vans.get(val[0], 0) + 1

    def unassign(self, pid: int) -> None:
        val = self.value.pop(pid)
        self.trips[val].remove(pid)
        if not self.trips[val]:
            del self.trips[val]
        vans = self.vans_in_slot[val[1]]
        vans[val[0]] -= 1
        if not vans[val[0]]:
            del vans[val[0]]


def verify(inst: CSPInstance, assignment: dict[int, Value]) -> dict[str, list]:
    """Independent check of a full assignment against all six rules. Returns violations per rule."""
    s = inst.settings
    out: dict[str, list] = {k: [] for k in RULES}
    for p in inst.parcels:
        if p.pid not in assignment:
            out["a"].append((p.pid, "unassigned"))
            continue
        v, slot = assignment[p.pid]
        if not (p.window[0] <= slot <= p.window[1]):
            out["a"].append(p.pid)
        if p.kind not in s.vehicle_capabilities[v]:
            out["b"].append(p.pid)
    trips: dict[Value, list] = {}
    for pid, val in assignment.items():
        trips.setdefault(val, []).append(inst.by_id[pid].cell)
    for val, cells in trips.items():
        if len(cells) > s.vehicle_capacity:
            out["c"].append(val)
        if not inst.tm.fits_d(cells):
            out["d"].append(val)
        elif not inst.tm.fits_f(cells):
            out["f"].append(val)
    for slot in {val[1] for val in trips}:
        if len({v for (v, sl) in trips if sl == slot}) > inst.bays_in(slot):
            out["e"].append(slot)
    return out


def is_valid(inst: CSPInstance, assignment: dict[int, Value]) -> bool:
    return not any(verify(inst, assignment).values())
