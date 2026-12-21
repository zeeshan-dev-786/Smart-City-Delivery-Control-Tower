"""Part B: Single-problem formulation of multi-stop delivery under twists, plus shared helpers."""

from __future__ import annotations

from dataclasses import dataclass
import time
import tracemalloc
from typing import Iterable

from environment.transitions import WAIT_ACTION, WAIT_COST, get_legal_actions
from environment.world import GridWorld

Cell = tuple[int, int]
DeliveryState = tuple[Cell, int, int]  # (position, delivered_bitmask, clock)
ParentMap = dict[DeliveryState, tuple[DeliveryState | None, Cell | None]]

# Clock value once every known closure has expired. From then on time no longer matters, so all
# later time steps share one state. It is -1 (not 0) because 0 is a real time step.
CLOCK_EXPIRED = -1
TERRAIN_NAMES = ("road", "grass", "mud", "ford")


@dataclass
class SearchResult:
    """Standardized output returned by every Part B search algorithm."""

    found: bool
    algorithm: str
    heuristic_name: str
    actions: list[Cell]
    path: list[Cell]
    cost: float              # planning cost = terrain cost + expected wind surcharge
    terrain_cost: float      # plain terrain cost of the same path
    steps: int
    nodes_expanded: int
    max_frontier_size: int
    peak_memory_kb: float
    runtime_ms: float
    terminated_reason: str = "goal_reached"


class DeliverySearchProblem:
    """Single-search-problem formulation for multi-stop parcel delivery."""

    def __init__(
        self,
        world: GridWorld,
        start: Cell | None = None,
        stops: Iterable[Cell] | None = None,
        active_blocks: frozenset[tuple[Cell, int]] | None = None,
        start_time: int = 0,
        avoid_terrains: Iterable[str] = (),
        required_order: tuple[Cell, ...] | None = None,
        include_wait: bool = True,
        wind_aware: bool = True,
    ) -> None:
        self.world = world
        self.start = start if start is not None else world.start
        self.stops = tuple(stops) if stops is not None else world.delivery_stops
        self.stop_to_idx = {stop: idx for idx, stop in enumerate(self.stops)}
        self.goal_mask = (1 << len(self.stops)) - 1
        snapshot = active_blocks if active_blocks is not None else world.temp_blocks.snapshot()
        self.active_blocks = frozenset((c, exp) for c, exp in snapshot if exp > start_time)
        self.max_block_expiry = max((exp for _, exp in self.active_blocks), default=0)
        self.start_time = start_time
        self.avoid_codes = {TERRAIN_NAMES.index(name) for name in avoid_terrains}
        self.required_order = required_order
        self.include_wait = include_wait
        self.wind_aware = wind_aware
        self.step_costs = world.planning_costs(wind_aware)
        self.min_terrain_cost = float(min(world.instance["terrain_cost"].values()))
        self.mst_cache: dict[tuple[str, int], float] = {}  # (heuristic, delivered mask) -> MST weight

    def initial_state(self) -> DeliveryState:
        return (self.start, self._deliver(self.start, 0), self._clock(self.start_time))

    def _clock(self, t: int) -> int:
        """Keep the real time while a known closure is active; afterwards collapse it."""
        return t if t < self.max_block_expiry else CLOCK_EXPIRED

    def is_goal(self, state: DeliveryState) -> bool:
        return state[1] == self.goal_mask

    def undelivered_stops(self, state: DeliveryState) -> list[Cell]:
        return [stop for idx, stop in enumerate(self.stops) if not state[1] & (1 << idx)]

    def _deliver(self, pos: Cell, mask: int) -> int:
        """Return the delivered mask after arriving at ``pos`` (respecting a required order)."""
        if pos not in self.stop_to_idx:
            return mask
        for stop in self.required_order or ():
            if not mask & (1 << self.stop_to_idx[stop]):
                if stop != pos:
                    return mask  # another stop has to be served first
                break
        return mask | (1 << self.stop_to_idx[pos])

    def successors(self, state: DeliveryState) -> list[tuple[Cell, DeliveryState, float]]:
        """Return ``(action, next_state, step_cost)`` triples from ``state``."""
        pos, mask, clock = state
        closures_active = clock != CLOCK_EXPIRED
        actions = get_legal_actions(
            self.world,
            pos,
            at_time=clock,
            active_blocks=self.active_blocks if closures_active else frozenset(),
            include_wait=self.include_wait and closures_active,  # waiting only helps with closures
        )
        next_clock = self._clock(clock + 1) if closures_active else CLOCK_EXPIRED

        results: list[tuple[Cell, DeliveryState, float]] = []
        for action in actions:
            if action == WAIT_ACTION:
                results.append((action, (pos, mask, next_clock), WAIT_COST))
                continue
            nxt = (pos[0] + action[0], pos[1] + action[1])
            # Avoided terrain is forbidden for travel, but a stop itself must stay reachable.
            if int(self.world.grid[nxt]) in self.avoid_codes and nxt not in self.stop_to_idx:
                continue
            results.append((action, (nxt, self._deliver(nxt, mask), next_clock), self.step_costs[nxt]))
        return results


def reconstruct_path(parent: ParentMap, goal_state: DeliveryState) -> tuple[list[Cell], list[Cell]]:
    """Reconstruct ``(actions, positions)`` by following parents back from the goal."""
    actions: list[Cell] = []
    positions: list[Cell] = []
    cur: DeliveryState | None = goal_state
    while cur is not None:
        positions.append(cur[0])
        prev, act = parent[cur]
        if act is not None:
            actions.append(act)
        cur = prev
    actions.reverse()
    positions.reverse()
    return actions, positions


class Meter:
    """Measures runtime and (optionally) peak memory of one search.

    tracemalloc slows Python down a lot, so runtime and memory are measured in separate runs
    (see ``measure`` below) and simulations switch memory tracking off.
    """

    def __init__(self, track_memory: bool) -> None:
        self._owns_trace = track_memory and not tracemalloc.is_tracing()
        if self._owns_trace:
            tracemalloc.start()
        self._t0 = time.perf_counter()

    @staticmethod
    def peak_kb() -> float:
        return tracemalloc.get_traced_memory()[1] / 1024.0 if tracemalloc.is_tracing() else 0.0

    def stop(self) -> tuple[float, float]:
        """Return ``(runtime_ms, peak_memory_kb)`` and stop tracing if this meter started it."""
        runtime_ms = (time.perf_counter() - self._t0) * 1000.0
        peak = self.peak_kb()
        if self._owns_trace:
            tracemalloc.stop()
        return round(runtime_ms, 3), round(peak, 2)


def build_result(
    problem: DeliverySearchProblem,
    meter: Meter,
    algorithm: str,
    heuristic_name: str,
    nodes_expanded: int,
    max_frontier: int,
    reason: str,
    actions: list[Cell] | None = None,
    path: list[Cell] | None = None,
    cost: float = float("inf"),
) -> SearchResult:
    """Package a finished search. It counts as found only when the reason is 'goal_reached'."""
    runtime_ms, peak_kb = meter.stop()
    found = reason == "goal_reached"
    return SearchResult(
        found=found,
        algorithm=algorithm,
        heuristic_name=heuristic_name,
        actions=list(actions or []),
        path=list(path or []),
        cost=round(cost, 4) if found else float("inf"),
        terrain_cost=problem.world.path_terrain_cost(path or []) if found else float("inf"),
        steps=len(actions or []),
        nodes_expanded=nodes_expanded,
        max_frontier_size=max_frontier,
        peak_memory_kb=peak_kb,
        runtime_ms=runtime_ms,
        terminated_reason=reason,
    )


def measure(search, make_problem, repeats: int = 3, **kwargs) -> SearchResult:
    """Run ``search`` fairly: median runtime without memory tracing, then memory in its own run.

    Each run gets a fresh problem and an empty distance cache, so the time and memory needed to
    build the heuristic's distance tables are charged to the search that uses them.
    """
    times = []
    for _ in range(repeats):
        problem = make_problem()
        problem.world.clear_cache()
        problem.step_costs = problem.world.planning_costs(problem.wind_aware)
        times.append(search(problem, track_memory=False, **kwargs).runtime_ms)
    problem = make_problem()
    problem.world.clear_cache()
    problem.step_costs = problem.world.planning_costs(problem.wind_aware)
    result = search(problem, track_memory=True, **kwargs)
    result.runtime_ms = sorted(times)[len(times) // 2]
    return result
