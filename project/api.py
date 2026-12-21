"""The two functions every project task calls: plan(start, goals) and cost(a, b).

Both run on the OEL code. plan() is the OEL A* (or any OEL planner) on the OEL search problem;
cost() is a reverse Dijkstra over the same step costs. A CostModel adds the two things the
project needs on top of the OEL:

* closed cells (a road_closure disruption): they cannot be entered;
* risk multipliers (Task 3): step cost = planning cost x (1 + lambda * P(delay)).

Multipliers are never below 1, so the OEL heuristic (computed on the plain costs) stays a lower
bound: A* with twist_mst is still admissible and consistent on risk-aware costs.
"""

from __future__ import annotations

import heapq
from typing import Iterable

from environment.world import CARDINAL_DIRS, GridWorld
from part_b.heuristics import DEFAULT_HEURISTIC
from part_b.search_problem import DeliverySearchProblem, SearchResult
from part_c.episode import run_planner

Cell = tuple[int, int]
INF = float("inf")


class CostModel:
    """Step costs of the city for one situation (closures + risk), with cached cost tables."""

    def __init__(
        self,
        world: GridWorld,
        multipliers: dict[Cell, float] | None = None,
        closed: Iterable[Cell] = (),
        wind_aware: bool = True,
    ) -> None:
        self.world = world
        self.multipliers = dict(multipliers or {})
        if any(m < 1.0 for m in self.multipliers.values()):
            raise ValueError("risk multipliers must be >= 1")
        self.closed = frozenset(closed)
        self.wind_aware = wind_aware
        base = world.planning_costs(wind_aware)
        # A closed cell keeps an infinite cost, so nothing can enter it.
        self.step_costs = {c: (INF if c in self.closed else v * self.multipliers.get(c, 1.0)) for c, v in base.items()}
        self._tables: dict[Cell, dict[Cell, float]] = {}

    def with_changes(self, multipliers: dict[Cell, float] | None = None, closed: Iterable[Cell] | None = None) -> "CostModel":
        return CostModel(
            self.world,
            self.multipliers if multipliers is None else multipliers,
            self.closed if closed is None else closed,
            self.wind_aware,
        )

    def table_to(self, target: Cell) -> dict[Cell, float]:
        """Cheapest cost from every cell TO ``target``: reverse Dijkstra written from scratch."""
        if target not in self._tables:
            costs = self.step_costs
            dist: dict[Cell, float] = {target: 0.0} if costs.get(target, INF) < INF else {}
            heap = [(0.0, target)] if dist else []
            while heap:
                d, cell = heapq.heappop(heap)
                if d > dist[cell]:
                    continue
                for act in CARDINAL_DIRS:
                    prev = (cell[0] - act[0], cell[1] - act[1])
                    if prev not in costs or not self.world.static_move_legal(prev, act):
                        continue
                    nd = d + costs[cell]
                    if nd < dist.get(prev, INF):
                        dist[prev] = nd
                        heapq.heappush(heap, (nd, prev))
            self._tables[target] = dist
        return self._tables[target]

    def cost(self, a: Cell, b: Cell) -> float:
        """Travel cost from ``a`` to ``b`` (one-way streets make it direction dependent)."""
        return 0.0 if a == b else self.table_to(b).get(a, INF)

    def risk_free_cost(self, path: list[Cell]) -> float:
        """Plain planning cost of a path (no risk multipliers)."""
        base = self.world.planning_costs(self.wind_aware)
        return sum(base[c] for c in path[1:])

    def path_cost(self, path: list[Cell]) -> float:
        return sum(self.step_costs.get(c, INF) for c in path[1:])


class RouteTimeModel(CostModel):
    """cost(a, b) = plain cost of the route chosen with risk-aware costs.

    Risk changes WHICH road a van takes; the time that road takes is still its plain cost. The CSP
    of configuration C2 uses this, so its schedule is timed for the safer routes it will drive.
    """

    def __init__(self, risk_model: CostModel) -> None:
        super().__init__(risk_model.world, risk_model.multipliers, risk_model.closed, risk_model.wind_aware)
        self.plain = risk_model.world.planning_costs(risk_model.wind_aware)
        self._pair: dict[tuple[Cell, Cell], float] = {}

    def cost(self, a: Cell, b: Cell) -> float:
        if a == b:
            return 0.0
        if (a, b) not in self._pair:
            table = self.table_to(b)
            if a not in table:
                self._pair[(a, b)] = INF
            else:
                total, cur = 0.0, a
                while cur != b:
                    best = None
                    for act in CARDINAL_DIRS:
                        nxt = (cur[0] + act[0], cur[1] + act[1])
                        if nxt in table and self.world.static_move_legal(cur, act):
                            val = self.step_costs[nxt] + table[nxt]
                            if best is None or val < best[0] - 1e-9:
                                best = (val, nxt)
                    cur = best[1]
                    total += self.plain[cur]
                self._pair[(a, b)] = total
        return self._pair[(a, b)]


class ProjectSearchProblem(DeliverySearchProblem):
    """The OEL search problem with the project's step costs and closed cells."""

    def __init__(self, model: CostModel, *args, **kwargs) -> None:
        super().__init__(model.world, *args, **kwargs)
        self.step_costs = model.step_costs
        self.closed = model.closed

    def successors(self, state):
        return [s for s in super().successors(state) if s[1][0] not in self.closed]


def plan(
    start: Cell,
    goals: Iterable[Cell],
    model: CostModel | None = None,
    algorithm: str = "A*",
    heuristic: str = DEFAULT_HEURISTIC,
    world: GridWorld | None = None,
) -> SearchResult:
    """Route from ``start`` that visits every cell in ``goals`` (any order), using the OEL planners."""
    if model is None:
        model = CostModel(world or _default_world())
    goals = tuple(dict.fromkeys(g for g in goals if g != start))
    if not goals:
        return SearchResult(True, algorithm, heuristic, [], [start], 0.0, 0.0, 0, 0, 0, 0.0, 0.0)
    problem = ProjectSearchProblem(model, start, goals, active_blocks=frozenset(), include_wait=False)
    return run_planner(problem, algorithm, heuristic)


def cost(a: Cell, b: Cell, model: CostModel | None = None) -> float:
    """Travel cost between two cells under ``model`` (default: the plain OEL city)."""
    return (model or _default_model()).cost(a, b)


_DEFAULT: dict[str, object] = {}


def _default_world() -> GridWorld:
    if "world" not in _DEFAULT:
        _DEFAULT["world"] = GridWorld.from_config()
    return _DEFAULT["world"]  # type: ignore[return-value]


def _default_model() -> CostModel:
    if "model" not in _DEFAULT:
        _DEFAULT["model"] = CostModel(_default_world())
    return _DEFAULT["model"]  # type: ignore[return-value]
