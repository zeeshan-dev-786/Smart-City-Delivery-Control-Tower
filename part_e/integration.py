"""Part E: AgentController, the single object behind the UI.

It owns the world, the running DeliveryEpisode (Parts B and C) and the LLM dispatcher (Part D).
"""

from __future__ import annotations

from typing import Any

from config.settings import DLS_DEPTH_LIMIT, SEED_BASE
from environment.world import GridWorld
from part_b.heuristics import DEFAULT_HEURISTIC
from part_b.search_problem import SearchResult
from part_c.episode import DeliveryEpisode, MissionConstraints
from part_d.dispatcher import LLMDispatcher
from part_d.toolkit import MissionState

UI_MAX_STEPS = 400  # the UI shows complete journeys, so it allows more time than the Part C games


class AgentController:
    """Connects UI, planners, rival, simulator and dispatcher."""

    def __init__(self, world: GridWorld | None = None, seed: int = SEED_BASE, use_llm: bool = True) -> None:
        self.world = world or GridWorld.from_config()
        self.seed = seed
        self.algorithm = "A*"
        self.heuristic = DEFAULT_HEURISTIC
        self.dls_depth_limit = DLS_DEPTH_LIMIT
        self.dispatcher = LLMDispatcher(self.world, use_validation=True, use_llm=use_llm)
        self.last_dispatch: dict[str, Any] | None = None
        self.request_active = False  # True while a natural-language request controls the plan
        self.reset()

    def reset(self) -> None:
        """Start again at the depot with the current world settings."""
        self.episode = DeliveryEpisode(
            self.world,
            seed=self.seed,
            max_steps=UI_MAX_STEPS,
            algorithm=self.algorithm,
            heuristic=self.heuristic,
        )
        self.episode.dls_depth_limit = self.dls_depth_limit
        self.episode.log("Simulation reset.")
        self.dispatcher.toolkit.reset()
        self.last_dispatch = None
        self.request_active = False

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def select_planner(self, algorithm: str, heuristic: str, dls_depth_limit: int = DLS_DEPTH_LIMIT) -> None:
        """Use the sidebar choice, unless a natural-language request is currently in charge."""
        changed = (algorithm, heuristic, dls_depth_limit) != (self.algorithm, self.heuristic, self.dls_depth_limit)
        self.algorithm, self.heuristic, self.dls_depth_limit = algorithm, heuristic, dls_depth_limit
        if changed and not self.request_active:
            self._apply_planner(algorithm, heuristic)

    def _apply_planner(self, algorithm: str, heuristic: str) -> None:
        self.episode.algorithm = algorithm
        self.episode.heuristic = heuristic
        self.episode.dls_depth_limit = self.dls_depth_limit
        self.episode.clear_plan()

    def update_parameters(
        self,
        slip_probability: float,
        wind_drift_prob: float,
        temp_block_prob: float,
        max_temp_blocks: int,
        temp_block_duration: int,
        adversary_depth: int,
    ) -> None:
        world, blocks = self.world, self.world.temp_blocks
        if wind_drift_prob != world.wind_drift_prob:
            world.wind_drift_prob = float(wind_drift_prob)
            self.episode.clear_plan()  # wind is part of the planning cost
        world.slip_probability = float(slip_probability)
        world.adversary_depth = int(adversary_depth)
        blocks.prob_per_step = float(temp_block_prob)
        blocks.max_active = int(max_temp_blocks)
        blocks.duration = int(temp_block_duration)

    def change_instance(
        self,
        stop_number: int | None = None,
        stop_cell: tuple[int, int] | None = None,
        twists: dict[str, bool] | None = None,
        rival_type: str | None = None,
    ) -> None:
        """Live viva changes to the instance itself; the run restarts from the depot."""
        if stop_number is not None and stop_cell is not None:
            if self.world.delivery_stops[stop_number - 1] != tuple(stop_cell):
                self.world.set_stop(stop_number - 1, stop_cell)
        for name, enabled in (twists or {}).items():
            if enabled != (name in self.world.twists):
                self.world.set_twist(name, enabled)
        if rival_type is not None:
            self.world.set_rival_type(rival_type)
        self.reset()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def plan_from_controls(self) -> SearchResult | None:
        """Plan with the sidebar settings and forget constraints of an earlier request."""
        self.request_active = False
        self.episode.constraints = MissionConstraints()
        self.dispatcher.toolkit.forget_plan(self.algorithm)
        self._apply_planner(self.algorithm, self.heuristic)
        return self.episode.plan_route()

    def step(self) -> str:
        return self.episode.step()

    def dispatch_nl(self, request: str) -> dict[str, Any]:
        """Send a request to the dispatcher, starting from the agent's CURRENT situation."""
        episode, toolkit = self.episode, self.dispatcher.toolkit
        toolkit.mission = MissionState(episode.agent_pos, tuple(episode.delivered_order), episode.time_step)
        out = self.last_dispatch = self.dispatcher.dispatch(request)
        episode.log(f"Part D ({out['backend']}): {request}")
        if out["rejected_by_validator"]:
            episode.log(f"Part D validator rejected the request: {out['validation_errors']}")
        route = out["route_call"]
        if route and out["success"]:
            # The same algorithm and constraints stay in force for every later replanning.
            self.request_active = True
            episode.constraints = toolkit.last_constraints
            self._apply_planner(toolkit.last_algorithm, DEFAULT_HEURISTIC)
            episode.plan_route()
        return out
