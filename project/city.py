"""The company's city: corridors, customers, closed road segments, the time model and parcels.

Time model (our design choice, justified in the report)
------------------------------------------------------
* 1 unit of OEL planning cost = 1 minute of driving under ideal conditions.
* Slips make real drives longer. ``slip_factor`` is the mean ratio real/planned cost measured
  with the OEL simulator (slip on, wind off), so drive_time(a, b) = slip_factor * cost(a, b).
* A van's trip in one slot is depot -> its parcels -> depot and must fit in ``slot_length``.
* Wind reserve (rule f): wind pushes add a measured extra share ``wind_reserve`` on top, so
  trip_time * (1 + wind_reserve) must also fit.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from itertools import permutations

import numpy as np

from environment.world import GridWorld
from project.api import INF, CostModel
from project.settings import ProjectSettings

Cell = tuple[int, int]
CORRIDORS = ("north", "east", "south", "west")


# ---------------------------------------------------------------------------
# Corridors: four sectors around the depot
# ---------------------------------------------------------------------------
def corridor_of(cell: Cell, depot: Cell) -> int:
    dr, dc = cell[0] - depot[0], cell[1] - depot[1]
    if abs(dr) >= abs(dc):
        return 0 if dr < 0 else 2
    return 1 if dc > 0 else 3


def corridor_map(world: GridWorld) -> dict[Cell, int]:
    return {(int(r), int(c)): corridor_of((int(r), int(c)), world.start) for r, c in np.argwhere(world.grid >= 0)}


# ---------------------------------------------------------------------------
# Customers
# ---------------------------------------------------------------------------
def select_customers(world: GridWorld, settings: ProjectSettings) -> list[Cell]:
    """The 6 OEL stops plus more cells, reachable to and from the depot, at least 4 per corridor."""
    model = CostModel(world)
    back = model.table_to(world.start)
    out_ok = lambda c: model.cost(world.start, c) < INF and back.get(c, INF) < INF
    chosen = [s for s in world.delivery_stops if out_ok(s)]
    rng = np.random.default_rng(settings.seed)
    pool = [(int(r), int(c)) for r, c in np.argwhere(world.grid == 0)]  # road cells: kerbside deliveries
    pool = [c for c in pool if c != world.start and c not in chosen and out_ok(c)]
    rng.shuffle(pool)
    per = {k: sum(corridor_of(c, world.start) == k for c in chosen) for k in range(4)}
    for c in pool:  # first fill every corridor up to 4 customers
        if len(chosen) >= settings.n_customers:
            break
        k = corridor_of(c, world.start)
        if per[k] < 4 and min(abs(c[0] - x[0]) + abs(c[1] - x[1]) for x in chosen) >= 2:
            chosen.append(c)
            per[k] += 1
    for c in pool:  # then any spread-out cell
        if len(chosen) >= settings.n_customers:
            break
        if c not in chosen and min(abs(c[0] - x[0]) + abs(c[1] - x[1]) for x in chosen) >= 2:
            chosen.append(c)
    return chosen


# ---------------------------------------------------------------------------
# Road segments that a road_closure event closes
# ---------------------------------------------------------------------------
def closure_segment(world: GridWorld, customers: list[Cell], corridor: int, size: int) -> list[Cell]:
    """The busiest road cells of a corridor (most used by cheapest depot<->customer routes).

    A cell is only closed if every customer stays reachable to and from the depot.
    """
    model = CostModel(world)
    usage: dict[Cell, int] = {}
    for cust in customers:
        for a, b in ((world.start, cust), (cust, world.start)):
            for cell in _cheapest_path(model, a, b)[1:-1]:
                usage[cell] = usage.get(cell, 0) + 1
    protected = {world.start, *customers}
    candidates = sorted(
        (c for c in usage if corridor_of(c, world.start) == corridor and world.grid[c] == 0 and c not in protected),
        key=lambda c: (-usage[c], c),
    )
    closed: list[Cell] = []
    for cell in candidates:
        if len(closed) >= size:
            break
        trial = CostModel(world, closed=[*closed, cell])
        back = trial.table_to(world.start)
        if all(trial.cost(world.start, c) < INF and back.get(c, INF) < INF for c in customers):
            closed.append(cell)
    return closed


def _cheapest_path(model: CostModel, a: Cell, b: Cell) -> list[Cell]:
    """Follow the cost table downhill from a to b."""
    table = model.table_to(b)
    if a not in table:
        return []
    path, cur = [a], a
    while cur != b:
        best = None
        for d in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (cur[0] + d[0], cur[1] + d[1])
            if nxt in table and model.world.static_move_legal(cur, d):
                val = model.step_costs[nxt] + table[nxt]
                if best is None or val < best[0] - 1e-9:
                    best = (val, nxt)
        cur = best[1]
        path.append(cur)
    return path


# ---------------------------------------------------------------------------
# Time model
# ---------------------------------------------------------------------------
@dataclass
class TimeModel:
    model: CostModel
    depot: Cell
    slot_length: float
    slip_factor: float = 1.0
    wind_reserve: float = 0.0

    def __post_init__(self) -> None:
        self._trip_cache: dict[frozenset, tuple[float, tuple[Cell, ...]]] = {}

    def drive_time(self, a: Cell, b: Cell) -> float:
        return self.slip_factor * self.model.cost(a, b)

    def trip(self, cells) -> tuple[float, tuple[Cell, ...]]:
        """Fastest round trip depot -> cells -> depot: (minutes, visiting order).

        Up to 6 stops every order is tried (one-way streets make the direction matter);
        bigger trips use nearest neighbour.
        """
        key = frozenset(cells)
        if key not in self._trip_cache:
            stops = sorted(key)
            if not stops:
                res = (0.0, ())
            elif len(stops) <= 6:
                res = min(
                    ((self._tour_time(order), order) for order in permutations(stops)),
                    key=lambda t: t[0],
                )
            else:
                order, cur, todo = [], self.depot, set(stops)
                while todo:
                    nxt = min(todo, key=lambda c: (self.drive_time(cur, c), c))
                    order.append(nxt)
                    todo.remove(nxt)
                    cur = nxt
                res = (self._tour_time(tuple(order)), tuple(order))
            self._trip_cache[key] = res
        return self._trip_cache[key]

    def _tour_time(self, order) -> float:
        t, cur = 0.0, self.depot
        for c in order:
            t += self.drive_time(cur, c)
            cur = c
        return t + self.drive_time(cur, self.depot)

    def fits_d(self, cells) -> bool:
        """Rule (d): the van has time to drive depot -> each parcel -> depot within the slot."""
        return self.trip(cells)[0] <= self.slot_length

    def fits_f(self, cells) -> bool:
        """Rule (f), wind twist: the same trip plus the measured wind reserve still fits."""
        return self.trip(cells)[0] * (1.0 + self.wind_reserve) <= self.slot_length


# ---------------------------------------------------------------------------
# Parcels
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Parcel:
    pid: int
    cell: Cell
    window: tuple[int, int]   # first and last allowed slot, 0-based, inclusive
    kind: str                 # standard | cold_chain | fragile

    def to_dict(self) -> dict:
        return asdict(self)


def generate_parcels(
    settings: ProjectSettings,
    customers: list[Cell],
    tm: TimeModel,
    n: int,
    seed: int,
    unavailable: set[tuple[int, int]] = frozenset(),
) -> tuple[list[Parcel], dict[int, tuple[int, int]]]:
    """Random parcels for one day, built around a hidden feasible schedule.

    Trips are drawn slot by slot (at most ``charging_bays`` vans per slot); each trip gets
    customers that keep rules (c), (d) and (f); each parcel's window contains its hidden slot and
    its kind fits the hidden van. So every instance has at least one solution, but the solver
    does not know it. Returns (parcels, hidden schedule).
    """
    rng = np.random.default_rng(seed)
    H, W, cap, bays = settings.horizon_slots, settings.time_window_width_slots, settings.vehicle_capacity, settings.charging_bays
    caps = settings.vehicle_capabilities
    trips: list[tuple[int, int]] = []
    for s in range(H):
        vans = [v for v in rng.permutation(settings.fleet_size) if (int(v), s) not in unavailable][:bays]
        trips += [(int(v), s) for v in vans]
    rng.shuffle(trips)
    loads: dict[tuple[int, int], list[Cell]] = {t: [] for t in trips}
    planted: list[tuple[Cell, tuple[int, int]]] = []
    for _round in range(cap):
        for t in trips:
            if len(planted) >= n:
                break
            cur = loads[t]
            options = [c for c in customers if c not in cur]
            rng.shuffle(options)
            # prefer customers close to the trip's first stop, so trips stay compact
            if cur:
                options.sort(key=lambda c: tm.drive_time(cur[0], c))
                options = options[: max(4, len(options) // 3)]
                rng.shuffle(options)
            for c in options:
                if tm.fits_f([*cur, c]):
                    cur.append(c)
                    planted.append((c, t))
                    break
    if len(planted) < n:
        raise RuntimeError(f"Only {len(planted)} of {n} parcels fit the day; the instance is infeasible.")
    order = rng.permutation(len(planted))
    parcels, hidden = [], {}
    for pid, idx in enumerate(order):
        cell, (van, slot) = planted[idx]
        lo = int(np.clip(slot - rng.integers(0, W), 0, H - W))
        specials = [k for k in caps[van] if k != "standard"]
        kind = str(rng.choice(specials)) if specials and rng.random() < settings.special_share else "standard"
        parcels.append(Parcel(pid, cell, (lo, lo + W - 1), kind))
        hidden[pid] = (van, slot)
    return parcels, hidden
