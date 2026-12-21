"""GridWorld environment model integrating terrain, one-way streets, wind drift, and temporary blocks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
from typing import Any

import numpy as np

from config.settings import (
    ONE_WAY_FRACTION,
    PROPOSED_THIRD_TWIST,
    SEED_BASE,
    TEMP_BLOCK_DURATION,
    TEMP_BLOCK_MAX_ACTIVE,
    TEMP_BLOCK_PROB_PER_STEP,
    WIND_DIRECTION,
    WIND_DRIFT_PROBABILITY,
    load_instance,
)
from environment.cost_map import build_cost_map_numpy
from environment.temporary_blocks import TemporaryBlockManager

CARDINAL_DIRS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_NAMES: dict[tuple[int, int], str] = {
    (-1, 0): "UP",
    (1, 0): "DOWN",
    (0, -1): "LEFT",
    (0, 1): "RIGHT",
    (0, 0): "WAIT",
}
RIVAL_TYPES = ("chaser", "blocker", "interceptor")
WIND_TWIST = "wind_drift"
ONE_WAY_TWIST = "one_way_streets"
DRIFT_COST_FACTOR = 0.5  # A wind push into a cell costs half of that cell's terrain cost

Cell = tuple[int, int]


@dataclass
class GridWorld:
    """Complete world representation for the CS-370 OEL delivery environment."""

    instance: dict[str, Any]
    grid: np.ndarray
    cost_map: np.ndarray
    start: Cell
    delivery_stops: tuple[Cell, ...]
    one_way_streets: dict[Cell, Cell] = field(default_factory=dict)
    temp_blocks: TemporaryBlockManager = field(init=False)
    wind_direction: Cell = WIND_DIRECTION
    wind_drift_prob: float = WIND_DRIFT_PROBABILITY

    def __post_init__(self) -> None:
        self.size = int(self.instance["grid_size"])
        self.slip_probability = float(self.instance["slip_probability"])
        self.adversary_type = str(self.instance["adversary"])
        self.adversary_depth = int(self.instance["adversary_search_depth"])
        # Active twists: the two assigned by the script plus the group's own third twist.
        self.twists: set[str] = {*self.instance.get("twists", []), PROPOSED_THIRD_TWIST}
        self._cache: dict[Any, Any] = {}

        self.temp_blocks = TemporaryBlockManager(
            grid=self.grid,
            excluded_cells={self.start, *self.delivery_stops},
            duration=TEMP_BLOCK_DURATION,
            max_active=TEMP_BLOCK_MAX_ACTIVE,
            prob_per_step=TEMP_BLOCK_PROB_PER_STEP,
            seed=SEED_BASE,
        )
        if not self.one_way_streets:
            self.one_way_streets = self._generate_safe_one_way_streets()
        self._all_one_way_streets = dict(self.one_way_streets)
        if ONE_WAY_TWIST not in self.twists:
            self.one_way_streets = {}

    @classmethod
    def from_config(cls) -> GridWorld:
        """Load the saved group instance and construct a GridWorld."""
        instance, grid = load_instance()
        return cls(
            instance=instance,
            grid=grid,
            cost_map=build_cost_map_numpy(grid, instance["terrain_cost"]),
            start=tuple(instance["start"]),
            delivery_stops=tuple(tuple(s) for s in instance["delivery_stops"]),
        )

    # ------------------------------------------------------------------
    # Basic cell queries
    # ------------------------------------------------------------------
    def in_bounds(self, pos: Cell) -> bool:
        r, c = pos
        return 0 <= r < self.size and 0 <= c < self.size

    def is_permanent_obstacle(self, pos: Cell) -> bool:
        r, c = pos
        return int(self.grid[r, c]) < 0

    def is_traversable(self, pos: Cell, at_time: int | None = None) -> bool:
        if not self.in_bounds(pos) or self.is_permanent_obstacle(pos):
            return False
        return not self.temp_blocks.is_blocked(pos, at_time=at_time)

    def static_move_legal(self, pos: Cell, action: Cell) -> bool:
        """Legality under permanent rules only: borders, obstacles and one-way streets."""
        allowed_out = self.one_way_streets.get(pos)
        if allowed_out is not None and action != allowed_out:
            return False
        nxt = (pos[0] + action[0], pos[1] + action[1])
        if not self.in_bounds(nxt) or self.is_permanent_obstacle(nxt):
            return False
        # A one-way cell can only be entered while moving in its own direction.
        allowed_in = self.one_way_streets.get(nxt)
        return allowed_in is None or action == allowed_in

    # ------------------------------------------------------------------
    # Wind-aware planning cost and road distances (cached per configuration)
    # ------------------------------------------------------------------
    @property
    def wind_active(self) -> bool:
        return WIND_TWIST in self.twists and self.wind_drift_prob > 0

    def planning_costs(self, wind_aware: bool = True) -> dict[Cell, float]:
        """Expected cost of entering each cell.

        cost(n) = terrain(n) + P(drift) * 0.5 * terrain(cell the wind pushes into)

        The second term is the wind twist inside the planner's cost function. It is only added
        where a push is legal, and it is never negative, so cost(n) >= terrain(n) always holds.
        """
        use_wind = wind_aware and self.wind_active
        key = ("costs", use_wind, self.wind_drift_prob if use_wind else 0.0)
        if key not in self._cache:
            costs: dict[Cell, float] = {}
            for r, c in np.argwhere(self.grid >= 0):
                cell = (int(r), int(c))
                cost = float(self.cost_map[cell])
                if use_wind and self.static_move_legal(cell, self.wind_direction):
                    pushed = (cell[0] + self.wind_direction[0], cell[1] + self.wind_direction[1])
                    cost += self.wind_drift_prob * DRIFT_COST_FACTOR * float(self.cost_map[pushed])
                costs[cell] = cost
            self._cache[key] = costs
        return self._cache[key]

    def road_distance(self, target: Cell, wind_aware: bool = True) -> dict[Cell, float]:
        """Cheapest planning cost from every cell TO ``target`` (reverse Dijkstra, from scratch).

        Temporary closures are ignored, which makes this a relaxed problem: with closures the
        real cost can only be equal or higher. Cells that cannot reach ``target`` are absent.
        """
        use_wind = wind_aware and self.wind_active
        key = ("dist", target, use_wind, self.wind_drift_prob if use_wind else 0.0)
        if key not in self._cache:
            costs = self.planning_costs(wind_aware)
            dist: dict[Cell, float] = {target: 0.0}
            heap: list[tuple[float, Cell]] = [(0.0, target)]
            while heap:
                d, cell = heapq.heappop(heap)
                if d > dist[cell]:
                    continue
                step_into_cell = costs[cell]
                for action in CARDINAL_DIRS:
                    prev = (cell[0] - action[0], cell[1] - action[1])
                    if prev not in costs or not self.static_move_legal(prev, action):
                        continue
                    new_d = d + step_into_cell
                    if new_d < dist.get(prev, float("inf")):
                        dist[prev] = new_d
                        heapq.heappush(heap, (new_d, prev))
            self._cache[key] = dist
        return self._cache[key]

    def clear_cache(self) -> None:
        self._cache.clear()

    def path_terrain_cost(self, path: list[Cell]) -> float:
        """Plain terrain cost of a path (waiting costs 1), without the expected wind surcharge."""
        total = 0.0
        for prev, cur in zip(path, path[1:]):
            total += 1.0 if prev == cur else float(self.cost_map[cur])
        return total

    # ------------------------------------------------------------------
    # One-way street generation
    # ------------------------------------------------------------------
    def _flood(self, one_ways: dict[Cell, Cell], forward: bool) -> set[Cell]:
        """Cells reachable from the depot (forward) or able to reach the depot (backward)."""
        original, self.one_way_streets = self.one_way_streets, one_ways
        seen = {self.start}
        queue = deque([self.start])
        while queue:
            cell = queue.popleft()
            for action in CARDINAL_DIRS:
                sign = 1 if forward else -1
                other = (cell[0] + sign * action[0], cell[1] + sign * action[1])
                if other in seen or not self.in_bounds(other) or self.is_permanent_obstacle(other):
                    continue
                legal = (
                    self.static_move_legal(cell, action)
                    if forward
                    else self.static_move_legal(other, action)
                )
                if legal:
                    seen.add(other)
                    queue.append(other)
        self.one_way_streets = original
        return seen

    def is_safe_network(self, one_ways: dict[Cell, Cell]) -> bool:
        """True if every stop is reachable and NO reachable cell is a trap.

        A trap is a cell the agent can be pushed into (by a slip or wind) but never leave.
        If every reachable cell can return to the depot, any stop is reachable from anywhere.
        """
        reachable = self._flood(one_ways, forward=True)
        can_return = self._flood(one_ways, forward=False)
        return reachable <= can_return and all(stop in reachable for stop in self.delivery_stops)

    def _generate_safe_one_way_streets(self) -> dict[Cell, Cell]:
        """Assign one-way directions to a fraction of road cells while preserving full solvability."""
        rng = np.random.default_rng(int(self.instance["instance_id"], 16))
        road_cells = [
            (int(r), int(c))
            for r, c in np.argwhere(self.grid == 0)
            if (int(r), int(c)) != self.start and (int(r), int(c)) not in self.delivery_stops
        ]
        rng.shuffle(road_cells)
        target_count = int(len(road_cells) * ONE_WAY_FRACTION)
        one_ways: dict[Cell, Cell] = {}

        for cell in map(tuple, road_cells):
            if len(one_ways) >= target_count:
                break
            valid_dirs = [
                (dr, dc)
                for dr, dc in CARDINAL_DIRS
                if self.in_bounds((cell[0] + dr, cell[1] + dc))
                and not self.is_permanent_obstacle((cell[0] + dr, cell[1] + dc))
            ]
            if not valid_dirs:
                continue
            one_ways[cell] = valid_dirs[int(rng.integers(0, len(valid_dirs)))]
            if not self.is_safe_network(one_ways):
                del one_ways[cell]
        return one_ways

    # ------------------------------------------------------------------
    # Live changes (viva): stop location, twist flags, rival type
    # ------------------------------------------------------------------
    def set_stop(self, index: int, cell: Cell) -> None:
        """Move delivery stop ``index`` (0-based) to ``cell``; raises ValueError if impossible."""
        cell = (int(cell[0]), int(cell[1]))
        if not self.in_bounds(cell):
            raise ValueError(f"{cell} is outside the {self.size}x{self.size} grid.")
        if self.is_permanent_obstacle(cell):
            raise ValueError(f"{cell} is a permanent obstacle.")
        if cell == self.start or cell in self.delivery_stops:
            raise ValueError(f"{cell} is already the depot or a delivery stop.")
        if cell not in self._flood({}, forward=True):
            raise ValueError(f"{cell} cannot be reached from the depot.")

        stops = list(self.delivery_stops)
        stops[index] = cell
        self.delivery_stops = tuple(stops)
        self.temp_blocks.set_excluded({self.start, *stops})

        # Keep the existing streets, dropping only those that conflict with the new stop.
        kept: dict[Cell, Cell] = {}
        for street, direction in self._all_one_way_streets.items():
            if street == cell:
                continue
            kept[street] = direction
            if not self.is_safe_network(kept):
                del kept[street]
        self._all_one_way_streets = kept
        self.one_way_streets = dict(kept) if ONE_WAY_TWIST in self.twists else {}
        self.clear_cache()

    def set_twist(self, name: str, enabled: bool) -> None:
        """Switch one of the three twists on or off."""
        if enabled:
            self.twists.add(name)
        else:
            self.twists.discard(name)
        if name == ONE_WAY_TWIST:
            self.one_way_streets = dict(self._all_one_way_streets) if enabled else {}
        if name == PROPOSED_THIRD_TWIST:
            self.temp_blocks.enabled = enabled
            if not enabled:
                self.temp_blocks.active_blocks.clear()
        self.clear_cache()

    def set_rival_type(self, rival_type: str) -> None:
        if rival_type not in RIVAL_TYPES:
            raise ValueError(f"Unknown rival type {rival_type!r}; choose from {RIVAL_TYPES}.")
        self.adversary_type = rival_type
