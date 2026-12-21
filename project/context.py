"""Everything the tasks share for one set of settings: world, customers, costs, time model.

build_context() is the single entry point. It runs the time-model calibration once with a fixed
seed, so the same settings always give the same context.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from environment.world import GridWorld
from project.api import CostModel
from project.calibration import calibrate
from project.city import CORRIDORS, TimeModel, closure_segment, corridor_map, select_customers
from project.settings import ProjectSettings, build_world, load_project_settings, apply_overrides

Cell = tuple[int, int]


@dataclass
class Context:
    settings: ProjectSettings
    world: GridWorld
    customers: list[Cell]
    model: CostModel
    tm: TimeModel
    calibration: dict
    corridor_of_cell: dict[Cell, int]
    segments: dict[int, list[Cell]] = field(default_factory=dict)

    def time_model(self, model: CostModel | None = None, rain: bool = False) -> TimeModel:
        """A time model with the same calibration on other costs (closures or risk)."""
        sf, wr = ("slip_factor_rain", "wind_reserve_rain") if rain else ("slip_factor", "wind_reserve")
        return TimeModel(model or self.model, self.world.start, self.settings.slot_length,
                         self.calibration[sf], self.calibration[wr])

    def segment(self, k: int) -> list[Cell]:
        if k not in self.segments:
            self.segments[k] = closure_segment(self.world, self.customers, k % 4, self.settings.closure_segment_size)
        return self.segments[k]

    def summary(self) -> dict:
        return {
            "customers": self.customers,
            "customers_per_corridor": {CORRIDORS[k]: sum(self.corridor_of_cell[c] == k for c in self.customers) for k in range(4)},
            "calibration": self.calibration,
            "slot_length": self.settings.slot_length,
        }


_CACHE: dict[str, Context] = {}


def build_context(settings: ProjectSettings | None = None, overrides=None) -> Context:
    settings = apply_overrides(settings or load_project_settings(), overrides)
    key = repr(settings.to_dict())
    if key not in _CACHE:
        world = build_world(settings)
        customers = select_customers(world, settings)
        cal = calibrate(world, customers, settings.seed)
        model = CostModel(world)
        tm = TimeModel(model, world.start, settings.slot_length, cal["slip_factor"], cal["wind_reserve"])
        _CACHE[key] = Context(settings, world, customers, model, tm, cal, corridor_map(world))
    return _CACHE[key]
