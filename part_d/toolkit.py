"""Part D: the three dispatcher tools, bound to one world and one delivery mission."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from config.settings import SEED_BASE
from environment.world import ONE_WAY_TWIST, WIND_TWIST, GridWorld
from part_b.heuristics import DEFAULT_HEURISTIC
from part_c.episode import DeliveryEpisode, MissionConstraints, plan_mission

Cell = tuple[int, int]


# ----------------------------------------------------------------------
# Argument schemas shown to the LLM. "thought" is how the model writes down its own reasoning;
# it is logged in the trace and removed before the tool runs.
# ----------------------------------------------------------------------
class PlanRouteArgs(BaseModel):
    thought: str = Field(default="", description="One or two sentences: why this tool and these arguments.")
    algorithm: str = Field(default="A*", description="Search algorithm: A*, UCS, BFS, DLS, IDS or Greedy.")
    stop_order: list[int] | None = Field(
        default=None,
        description="Stop numbers to serve first, in this order. Other stops follow in the cheapest order. "
        "Leave empty if the user gives no order.",
    )
    avoid_terrains: list[str] | None = Field(default=None, description="Terrain names that must not be crossed.")
    max_cost: float | None = Field(default=None, description="Upper limit for the route cost, if the user gives one.")


class SimulateArgs(BaseModel):
    thought: str = Field(default="", description="One or two sentences: why this tool and these arguments.")
    steps: int = Field(default=5, description="Number of time steps to simulate.")
    seed: int = Field(default=SEED_BASE, description="Random seed. Leave at the default unless asked.")


class InspectArgs(BaseModel):
    thought: str = Field(default="", description="One or two sentences: why this tool and these arguments.")
    at_time: int = Field(default=0, description="Time step for which closures are reported.")


@dataclass
class MissionState:
    """Where the delivery currently is; the UI updates this before every dispatch."""

    position: Cell
    delivered: tuple[Cell, ...] = ()
    time_step: int = 0


class DispatcherToolkit:
    """Executes plan_route, simulate and inspect_road_blocks for the current mission state."""

    def __init__(self, world: GridWorld) -> None:
        self.world = world
        self.mission = MissionState(position=world.start)
        self.forget_plan()

    def reset(self) -> None:
        self.mission = MissionState(position=self.world.start)
        self.forget_plan()

    def forget_plan(self, algorithm: str = "A*") -> None:
        """No accepted request is in force: simulate uses a normal route of this algorithm."""
        self.last_constraints = MissionConstraints()
        self.last_algorithm = algorithm
        self.refusal = ""

    def begin_request(self) -> None:
        """A refused route blocks simulate only within the same request."""
        self.refusal = ""

    def plan_route(
        self,
        algorithm: str = "A*",
        stop_order: list[int] | None = None,
        avoid_terrains: list[str] | None = None,
        max_cost: float | None = None,
    ) -> dict[str, Any]:
        """Call a Part B planner from the current position to all undelivered stops."""
        stops = self.world.delivery_stops
        remaining = tuple(s for s in stops if s not in self.mission.delivered)
        order = tuple(stops[number - 1] for number in stop_order or [])
        constraints = MissionConstraints(order, tuple(avoid_terrains or ()))
        result = plan_mission(
            self.world,
            self.mission.position,
            remaining,
            algorithm,
            DEFAULT_HEURISTIC,
            start_time=self.mission.time_step,
            avoid_terrains=constraints.avoid_terrains,
            required_order=order,
        )
        within_budget = result.found and (max_cost is None or result.cost <= max_cost)
        if within_budget:
            self.last_constraints, self.last_algorithm, self.refusal = constraints, result.algorithm, ""
        else:  # a route that breaks the user's limits must never be driven, not even in a simulation
            self.refusal = "the cost limit is exceeded" if result.found else "no route was found"

        # Driving past a stop is not a delivery while an earlier stop of the order is still open.
        served: list[Cell] = []
        for cell in result.path:
            pending = [s for s in order if s not in served]
            if cell in remaining and cell not in served and (not pending or cell == pending[0]):
                served.append(cell)
        return {
            "found": result.found,
            "within_budget": within_budget,
            "algorithm": result.algorithm,
            "cost": result.cost if result.found else None,
            "steps": result.steps,
            "delivery_order": [stops.index(cell) + 1 for cell in served],
            "nodes_expanded": result.nodes_expanded,
            "all_actions": result.actions,
            "path": result.path,
        }

    def simulate(self, steps: int = 5, seed: int = SEED_BASE) -> dict[str, Any]:
        """Drive the most recently planned route for some steps, with slip, wind and closures.

        Works on a copy of the world, so asking "what if" never changes the real delivery.
        Refuses if the route planned for this request was not found or is over the cost limit.
        """
        if self.refusal:
            return {"steps_simulated": 0, "refused": f"Nothing was simulated, because {self.refusal}."}
        episode = DeliveryEpisode(
            copy.deepcopy(self.world),
            seed=seed,
            with_rival=False,
            max_steps=self.mission.time_step + steps,
            algorithm=self.last_algorithm,
            constraints=self.last_constraints,
            start=self.mission.position,
            delivered=self.mission.delivered,
            start_time=self.mission.time_step,
            keep_closures=self.mission.time_step > 0,
        )
        episode.run()
        return {
            "steps_simulated": episode.time_step - self.mission.time_step,
            "final_position": episode.agent_pos,
            "total_cost": round(episode.total_cost, 2),
            "slips": episode.slips,
            "wind_drifts": episode.wind_drifts,
            "replans": episode.total_replans,
            "stops_delivered": [self.world.delivery_stops.index(s) + 1 for s in episode.delivered_order],
            "closures_seen": sum("road block appeared" in line for line in episode.event_log),
        }

    def inspect_road_blocks(self, at_time: int = 0) -> dict[str, Any]:
        """Custom twist tool: closures active at a time step, one-way streets and wind."""
        active = {
            str(cell): {"reopens_at": expiry, "remaining_steps": expiry - at_time}
            for cell, expiry in self.world.temp_blocks.active_blocks.items()
            if at_time < expiry
        }
        wind_on = WIND_TWIST in self.world.twists
        return {
            "at_time": at_time,
            "known_closures": active,
            "one_way_streets_active": ONE_WAY_TWIST in self.world.twists,
            "one_way_street_count": len(self.world.one_way_streets),
            "wind_pushes_towards": "east" if self.world.wind_direction == (0, 1) else self.world.wind_direction,
            "wind_drift_probability": self.world.wind_drift_prob if wind_on else 0.0,
        }

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run a tool by name; unknown names and bad arguments raise like any Python call."""
        tools = {
            "plan_route": self.plan_route,
            "simulate": self.simulate,
            "inspect_road_blocks": self.inspect_road_blocks,
        }
        if tool_name not in tools:
            raise ValueError(f"Unknown tool: {tool_name}")
        return tools[tool_name](**args)

    def langchain_tools(self) -> list[StructuredTool]:
        """The same three tools wrapped for LangChain, so the LLM can see their schemas."""
        specs = (
            (self.plan_route, PlanRouteArgs, "Plan a delivery route to all remaining stops with a search algorithm."),
            (self.simulate, SimulateArgs, "Simulate driving the last planned route (or the default route) for a "
                                          "number of steps with random slips, wind drift and road closures."),
            (self.inspect_road_blocks, InspectArgs, "Report temporary road closures, one-way streets and wind. "
                                                    "Use it for questions about road or wind status."),
        )
        return [
            StructuredTool(name=fn.__name__, func=fn, description=text, args_schema=schema)
            for fn, schema, text in specs
        ]
