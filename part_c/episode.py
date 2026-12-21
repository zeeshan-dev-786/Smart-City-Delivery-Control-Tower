"""One simulated delivery run: Sense -> Reason (A* or Alpha-Beta) -> Act (slip, wind, closures).

The Part C games, the Part E ablations, the dispatcher's simulate tool and the Streamlit UI all
use this one engine, so every number in the report comes from the same rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.settings import DLS_DEPTH_LIMIT, GAME_MAX_STEPS, RIVAL_ALERT_DISTANCE, SEED_BASE
from environment.rival import rival_moves_at
from environment.slip_simulator import simulate_stochastic_step
from environment.transitions import WAIT_ACTION, apply_deterministic_action
from environment.world import GridWorld
from part_b.astar import astar_search
from part_b.bfs import bfs_search
from part_b.dls import dls_search
from part_b.greedy import greedy_search
from part_b.heuristics import DEFAULT_HEURISTIC, HEURISTICS
from part_b.ids import ids_search
from part_b.search_problem import TERRAIN_NAMES, DeliverySearchProblem, SearchResult
from part_b.ucs import ucs_search
from part_c.alpha_beta import alpha_beta_search
from part_c.evaluation import EvalWeights, load_tuned_weights, manhattan
from part_c.game_state import GameState

Cell = tuple[int, int]
IDS_MAX_DEPTH = 80


def run_planner(
    problem: DeliverySearchProblem,
    algorithm: str = "A*",
    heuristic: str = DEFAULT_HEURISTIC,
    dls_depth_limit: int = DLS_DEPTH_LIMIT,
    track_memory: bool = False,
) -> SearchResult:
    """Run one Part B planner by name (interactive use: DLS / IDS prune repeated states)."""
    name = algorithm.strip().upper()
    heuristic = heuristic if heuristic in HEURISTICS else DEFAULT_HEURISTIC
    if name == "BFS":
        return bfs_search(problem, track_memory=track_memory)
    if name == "UCS":
        return ucs_search(problem, track_memory=track_memory)
    if name == "DLS":
        return dls_search(problem, dls_depth_limit, prune_repeats=True, track_memory=track_memory)
    if name == "IDS":
        return ids_search(problem, IDS_MAX_DEPTH, prune_repeats=True, track_memory=track_memory)
    if name == "GREEDY":
        return greedy_search(problem, heuristic, track_memory=track_memory)
    if name in ("A*", "ASTAR"):
        return astar_search(problem, heuristic, track_memory=track_memory)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def plan_mission(
    world: GridWorld,
    start: Cell,
    stops: tuple[Cell, ...],
    algorithm: str,
    heuristic: str = DEFAULT_HEURISTIC,
    start_time: int = 0,
    avoid_terrains: tuple[str, ...] = (),
    required_order: tuple[Cell, ...] = (),
    wind_aware: bool = True,
    dls_depth_limit: int = DLS_DEPTH_LIMIT,
) -> SearchResult:
    """Plan a route to all ``stops``.

    BFS, UCS, Greedy and A* solve it as one search problem. Depth-first planners (DLS, IDS)
    cannot reach a depth of about 50 moves in reasonable time, so they go stop by stop: first the
    required stops in order, then always the nearest remaining one.
    """
    options = dict(avoid_terrains=avoid_terrains, wind_aware=wind_aware)
    if algorithm.strip().upper() not in ("DLS", "IDS"):
        problem = DeliverySearchProblem(
            world, start, stops, start_time=start_time, required_order=required_order or None, **options
        )
        return run_planner(problem, algorithm, heuristic)

    position, now, todo = start, start_time, list(stops)
    total: SearchResult | None = None
    while todo:
        ordered = [s for s in required_order if s in todo]
        target = ordered[0] if ordered else min(
            todo, key=lambda s: world.road_distance(s).get(position, float("inf"))
        )
        problem = DeliverySearchProblem(world, position, (target,), start_time=now, **options)
        leg = run_planner(problem, algorithm, heuristic, dls_depth_limit)
        if total is None:
            total = leg
        else:
            total.nodes_expanded += leg.nodes_expanded
            total.runtime_ms += leg.runtime_ms
            total.found, total.terminated_reason = leg.found, leg.terminated_reason
            total.actions += leg.actions
            total.path += leg.path[1:]
            total.cost += leg.cost
            total.terrain_cost += leg.terrain_cost
            total.steps += leg.steps
        if not leg.found:
            total.actions, total.path, total.steps = [], [], 0
            return total
        position, now = target, now + leg.steps
        for cell in leg.path:  # stops passed on the way are served too, unless an order forbids it
            if cell == target or (cell in todo and not ordered):
                todo.remove(cell) if cell in todo else None
    return total


def spawn_rival(world: GridWorld, rng: np.random.Generator) -> Cell:
    """Random rival start 6 to 14 cells from the depot, never on the depot or on a stop."""
    free = [
        (int(r), int(c))
        for r, c in np.argwhere(world.grid >= 0)
        if (int(r), int(c)) != world.start and (int(r), int(c)) not in world.delivery_stops
    ]
    pool = [cell for cell in free if 6 <= manhattan(cell, world.start) <= 14] or free
    return pool[int(rng.integers(0, len(pool)))]


@dataclass
class MissionConstraints:
    """Routing wishes that bind both the planner and the game search, also after every replanning."""

    required_order: tuple[Cell, ...] = ()
    avoid_terrains: tuple[str, ...] = ()


class DeliveryEpisode:
    """State of one run plus ``step()``, which advances the world by one time step."""

    def __init__(
        self,
        world: GridWorld,
        seed: int = SEED_BASE,
        weights: EvalWeights | None = None,
        stochastic: bool = True,
        with_rival: bool = True,
        max_steps: int = GAME_MAX_STEPS,
        algorithm: str = "A*",
        heuristic: str = DEFAULT_HEURISTIC,
        wind_aware: bool = True,
        constraints: MissionConstraints | None = None,
        start: Cell | None = None,
        delivered: tuple[Cell, ...] = (),
        start_time: int = 0,
        keep_closures: bool = False,
    ) -> None:
        self.world = world
        self.weights = weights if weights is not None else load_tuned_weights()
        self.stochastic = stochastic
        self.max_steps = max_steps
        self.algorithm = algorithm
        self.heuristic = heuristic
        self.wind_aware = wind_aware
        self.constraints = constraints or MissionConstraints()
        self.dls_depth_limit = DLS_DEPTH_LIMIT

        self.rng = np.random.default_rng(seed)
        if not keep_closures:
            world.temp_blocks.reset(seed=seed)
        self.agent_pos: Cell = start if start is not None else world.start
        self.rival_pos: Cell | None = spawn_rival(world, self.rng) if with_rival else None
        self.delivered_order: list[Cell] = list(delivered)
        self.time_step = start_time
        self.total_cost = 0.0
        self.traveled_path: list[Cell] = [self.agent_pos]
        self.event_log: list[str] = []

        self.planned_actions: list[Cell] = []
        self.planned_path: list[Cell] = []
        self.plan_cost_left: float | None = None  # planning cost of the part not yet executed
        self.last_search: SearchResult | None = None

        self.slips = 0
        self.wind_drifts = 0
        self.replans = {"slip": 0, "wind": 0, "closure": 0, "rival": 0}
        self.slip_replans_near_rival = 0          # slips answered by Alpha-Beta instead of a new route
        self.slip_extra_costs: list[float] = []   # extra cost caused by each measured slip
        self.game_moves = 0                       # moves chosen by Alpha-Beta
        self.game_mispredictions = 0              # ... that did not land where the search assumed
        self.last_move_deviated = False

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    @property
    def delivered_mask(self) -> int:
        return sum(1 << i for i, s in enumerate(self.world.delivery_stops) if s in self.delivered_order)

    @property
    def remaining_stops(self) -> tuple[Cell, ...]:
        return tuple(s for s in self.world.delivery_stops if s not in self.delivered_order)

    @property
    def pending_order(self) -> tuple[Cell, ...]:
        """Stops of the required order that are still open."""
        return tuple(s for s in self.constraints.required_order if s in self.remaining_stops)

    @property
    def status(self) -> str:
        if not self.remaining_stops:
            return "all_delivered"
        if self.agent_pos == self.rival_pos:
            return "intercepted"
        return "running" if self.time_step < self.max_steps else "out_of_time"

    @property
    def rival_is_near(self) -> bool:
        return (
            self.rival_pos is not None
            and manhattan(self.agent_pos, self.rival_pos) <= RIVAL_ALERT_DISTANCE
        )

    @property
    def total_replans(self) -> int:
        return sum(self.replans.values())

    @property
    def avoid_cells(self) -> frozenset[Cell]:
        """Cells of avoided terrain. A stop that still waits for its parcel stays allowed, as in Part B."""
        codes = [TERRAIN_NAMES.index(name) for name in self.constraints.avoid_terrains]
        if not codes:
            return frozenset()
        cells = {(int(r), int(c)) for r, c in np.argwhere(np.isin(self.world.grid, codes))}
        return frozenset(cells - set(self.remaining_stops))

    def log(self, message: str) -> None:
        self.event_log.append(f"t={self.time_step}: {message}")

    # ------------------------------------------------------------------
    # Planning (Part B)
    # ------------------------------------------------------------------
    def clear_plan(self) -> None:
        self.planned_actions, self.planned_path, self.plan_cost_left = [], [], None

    def plan_route(self) -> SearchResult | None:
        """Plan from the CURRENT position, time and closures to all remaining stops."""
        remaining = self.remaining_stops
        if not remaining:
            self.clear_plan()
            return None

        def solve(algorithm: str) -> SearchResult:
            return plan_mission(
                self.world,
                self.agent_pos,
                remaining,
                algorithm,
                self.heuristic,
                start_time=self.time_step,
                avoid_terrains=self.constraints.avoid_terrains,
                required_order=self.pending_order,
                wind_aware=self.wind_aware,
                dls_depth_limit=self.dls_depth_limit,
            )

        result = solve(self.algorithm)
        if not result.found and self.algorithm.upper() in ("DLS", "IDS"):
            self.log(f"{result.algorithm} found no route ({result.terminated_reason}); using A* instead.")
            result = solve("A*")

        self.last_search = result
        self.planned_actions = list(result.actions)
        self.planned_path = list(result.path)
        self.plan_cost_left = result.cost if result.found else None
        if result.found:
            self.log(f"Planned route with {result.algorithm} (cost {result.cost:.1f}, {result.nodes_expanded} nodes).")
        else:
            self.log(f"{result.algorithm} found no route; waiting.")
        return result

    # ------------------------------------------------------------------
    # One time step
    # ------------------------------------------------------------------
    def step(self) -> str:
        """Advance the world by one time step and return the new status."""
        if self.status != "running":
            return self.status
        self._sense_closures()
        action = self._choose_action()
        self._execute(action)
        self._deliver()
        if self.status == "running" and self.last_move_deviated:
            self._replan_after_deviation()
        self._move_rival()
        self.time_step += 1
        return self.status

    def run(self) -> str:
        while self.step() == "running":
            pass
        return self.status

    def _sense_closures(self) -> None:
        _, closed = self.world.temp_blocks.step(self.time_step, agent_pos=self.agent_pos)
        if not closed:
            return
        self.log(f"Temp road block appeared at {closed[0]}.")
        cells_ahead = self.planned_path[-len(self.planned_actions):] if self.planned_actions else []
        if closed[0] in cells_ahead:
            self.replans["closure"] += 1
            self.plan_route()

    def _choose_action(self) -> Cell:
        self._chosen_by_game = self.rival_is_near
        if self._chosen_by_game:
            # The local game takes over. The old route is dropped, because the agent leaves it.
            if self.planned_actions:
                self.replans["rival"] += 1
                self.log("Rival is close: Alpha-Beta takes over.")
            self.clear_plan()
            state = self._game_state(is_max_turn=True)
            action = self._search_game(state)
            self.game_moves += 1
            return action if action is not None else WAIT_ACTION
        if not self.planned_actions:
            self.plan_route()
        return self.planned_actions.pop(0) if self.planned_actions else WAIT_ACTION

    def _execute(self, action: Cell) -> None:
        intended = (self.agent_pos[0] + action[0], self.agent_pos[1] + action[1])
        self._slipped = self._drifted = False
        if self.stochastic:
            out = simulate_stochastic_step(self.world, self.agent_pos, action, self.time_step, self.rng)
            self.agent_pos, cost = out.actual_pos, out.step_cost
            self._slipped, self._drifted = out.slipped, out.wind_drifted
        else:
            self.agent_pos, cost = apply_deterministic_action(self.world, self.agent_pos, action)
        self.total_cost += cost
        self._last_step_cost = cost
        self.traveled_path.append(self.agent_pos)
        self.slips += self._slipped
        self.wind_drifts += self._drifted
        self.last_move_deviated = self._slipped or self._drifted
        if self._slipped:
            self.log(f"Slipped to {self.agent_pos}.")
        if self._drifted:
            self.log(f"Wind drift pushed agent to {self.agent_pos}.")

        if self._chosen_by_game and self.agent_pos != intended:
            self.game_mispredictions += 1
        if self.plan_cost_left is not None and not self.last_move_deviated:
            expected = 1.0 if action == WAIT_ACTION else self.world.planning_costs(self.wind_aware)[intended]
            self.plan_cost_left -= expected

    def _deliver(self) -> None:
        pending = self.pending_order
        if pending and self.agent_pos != pending[0]:
            return  # the user asked for another stop first
        if self.agent_pos in self.remaining_stops:
            self.delivered_order.append(self.agent_pos)
            number = self.world.delivery_stops.index(self.agent_pos) + 1
            self.log(f"Delivered parcel at Stop {number} {self.agent_pos}!")

    def _replan_after_deviation(self) -> None:
        """Drop the old plan after every slip or wind push and decide again from the real position.

        Far from the rival the planner makes a new route at once. Near the rival the route is only
        cleared, because Alpha-Beta searches afresh for the next move.
        """
        self.replans["slip" if self._slipped else "wind"] += 1
        if self.rival_is_near:
            self.slip_replans_near_rival += self._slipped
            self.clear_plan()
            return
        old_cost_left = self.plan_cost_left
        self.plan_route()
        if self._slipped and old_cost_left is not None and self.plan_cost_left is not None:
            # extra = what this step really cost + new cost-to-go - old cost-to-go
            self.slip_extra_costs.append(self._last_step_cost + self.plan_cost_left - old_cost_left)

    def _move_rival(self) -> None:
        if self.status != "running" or self.rival_pos is None or not rival_moves_at(self.time_step):
            return
        state = self._game_state(is_max_turn=False)
        action = self._search_game(state)
        if action is not None:
            self.rival_pos = (self.rival_pos[0] + action[0], self.rival_pos[1] + action[1])
        if self.agent_pos == self.rival_pos:
            self.log("Agent was intercepted by the rival.")

    def _search_game(self, state: GameState) -> Cell | None:
        """Best move by Alpha-Beta. The user's avoided terrain also binds the agent in this search."""
        action, _, _ = alpha_beta_search(
            self.world, state, self.world.adversary_depth, self.weights, avoid_cells=self.avoid_cells
        )
        return action

    def _game_state(self, is_max_turn: bool) -> GameState:
        mask = self.delivered_mask
        if self.pending_order:  # only the stop whose turn it is counts as a goal in the game
            everything = (1 << len(self.world.delivery_stops)) - 1
            mask = everything & ~(1 << self.world.delivery_stops.index(self.pending_order[0]))
        return GameState(
            agent_pos=self.agent_pos,
            rival_pos=self.rival_pos,
            delivered_mask=mask,
            is_max_turn=is_max_turn,
            time_step=self.time_step if is_max_turn else self.time_step + 1,
            steps_remaining=max(1, self.max_steps - self.time_step - (0 if is_max_turn else 1)),
        )
