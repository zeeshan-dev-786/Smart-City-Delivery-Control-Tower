"""Project settings: the instance from oel_instance.py --project, our design choices, and live overrides.

The project instance (config/project_instance.json) is never edited. A viva change such as
``--override fleet_size=3`` is applied in memory on top of it and saved with every result.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any

from config.settings import CONFIG_DIR, GROUP_MEMBERS, RESULTS_DIR, stamp
from environment.world import GridWorld

PROJECT_INSTANCE_PATH = CONFIG_DIR / "project_instance.json"
PROJECT_RESULTS_DIR = RESULTS_DIR / "project"
PROJECT_SEED = int(GROUP_MEMBERS[0][1]) + 2026  # one fixed seed for all project experiments


@dataclass(frozen=True)
class Disruption:
    slot: int      # 1-based slot in which the event starts
    type: str      # road_closure | depot_outage | rival_swarm | vehicle_breakdown | rush_parcel
    target: int    # segment index | outage length in slots | rival moves | vehicle index | parcels


@dataclass(frozen=True)
class ProjectSettings:
    # ----- from the instance (oel_instance.py --project) -----
    fleet_size: int
    vehicle_capacity: int
    vehicle_capabilities: tuple[tuple[str, ...], ...]
    special_parcel_classes: tuple[str, ...]
    parcels_per_day: int
    stress_test_parcels: int
    horizon_slots: int
    time_window_width_slots: int
    charging_bays: int
    bn_extra_causes: tuple[str, ...]
    risk_lambda: float
    disruptions: tuple[Disruption, ...]
    # ----- OEL values that may be changed live -----
    slip_probability: float
    adversary: str
    adversary_search_depth: int
    # ----- our design choices (justified in the report) -----
    slot_length: float = 400.0        # time units per slot (1 unit = 1 unit of OEL planning cost);
                                      # the farthest customer's round trip with slips is about 360
    n_customers: int = 24             # 6 OEL stops + 18 more customer cells
    special_share: float = 0.35       # share of parcels that need cold-chain or fragile handling
    rush_hour_slots: tuple[int, ...] = (2, 3, 8, 9)
    closure_segment_size: int = 6     # road cells closed by a road_closure event
    interception_delay: float = 20.0  # minutes a van loses when the rival catches it
    rival_slowdown: float = 2.0       # a rival move takes 2 x the cell's cost: half the van's speed, as in the OEL
    seed: int = PROJECT_SEED
    extra: dict[str, Any] = field(default_factory=dict, compare=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("extra", None)
        return d


def load_project_settings(path: Path = PROJECT_INSTANCE_PATH) -> ProjectSettings:
    raw = json.loads(path.read_text(encoding="utf-8"))
    oel, ext = raw["oel_instance"], raw["project_extension"]
    return ProjectSettings(
        fleet_size=int(ext["fleet_size"]),
        vehicle_capacity=int(ext["vehicle_capacity"]),
        vehicle_capabilities=tuple(tuple(c) for c in ext["vehicle_capabilities"]),
        special_parcel_classes=tuple(ext["special_parcel_classes"]),
        parcels_per_day=int(ext["parcels_per_day"]),
        stress_test_parcels=int(ext["stress_test_parcels"]),
        horizon_slots=int(ext["horizon_slots"]),
        time_window_width_slots=int(ext["time_window_width_slots"]),
        charging_bays=int(ext["charging_bays"]),
        bn_extra_causes=tuple(ext["bn_extra_causes"]),
        risk_lambda=float(ext["risk_lambda"]),
        disruptions=tuple(Disruption(int(d["slot"]), str(d["type"]), int(d["target"])) for d in ext["disruptions"]),
        slip_probability=float(oel["slip_probability"]),
        adversary=str(oel["adversary"]),
        adversary_search_depth=int(oel["adversary_search_depth"]),
    )


# ---------------------------------------------------------------------------
# Live overrides (viva): --override key=value
# ---------------------------------------------------------------------------
INT_KEYS = {"fleet_size", "vehicle_capacity", "parcels_per_day", "stress_test_parcels", "horizon_slots",
            "time_window_width_slots", "charging_bays", "adversary_search_depth", "n_customers",
            "closure_segment_size", "seed"}
FLOAT_KEYS = {"risk_lambda", "slip_probability", "slot_length", "special_share", "interception_delay", "rival_slowdown"}
RIVAL_TYPES = ("chaser", "blocker", "interceptor")


def apply_overrides(settings: ProjectSettings, overrides: list[str] | dict[str, Any] | None) -> ProjectSettings:
    """Return new settings with ``key=value`` overrides applied and checked."""
    if not overrides:
        return settings
    pairs = overrides.items() if isinstance(overrides, dict) else (o.split("=", 1) for o in overrides)
    changes: dict[str, Any] = {}
    for key, value in pairs:
        key = key.strip()
        if key in INT_KEYS:
            changes[key] = int(value)
        elif key in FLOAT_KEYS:
            changes[key] = float(value)
        elif key == "adversary":
            if str(value) not in RIVAL_TYPES:
                raise ValueError(f"adversary must be one of {RIVAL_TYPES}")
            changes[key] = str(value)
        elif key == "disruptions":
            items = json.loads(value) if isinstance(value, str) else value
            changes[key] = tuple(Disruption(int(d["slot"]), str(d["type"]), int(d["target"])) for d in items)
        else:
            raise ValueError(f"Unknown setting '{key}'.")
    new = replace(settings, **changes)
    # A different fleet size keeps the instance's capability pattern, repeated or cut.
    if new.fleet_size != len(new.vehicle_capabilities):
        caps = settings.vehicle_capabilities
        new = replace(new, vehicle_capabilities=tuple(caps[i % len(caps)] for i in range(new.fleet_size)))
    _check(new)
    return new


def _check(s: ProjectSettings) -> None:
    rules = [
        (s.fleet_size >= 1, "fleet_size must be at least 1"),
        (s.vehicle_capacity >= 1, "vehicle_capacity must be at least 1"),
        (s.horizon_slots >= 2, "horizon_slots must be at least 2"),
        (1 <= s.time_window_width_slots <= s.horizon_slots, "time window must fit in the day"),
        (s.charging_bays >= 1, "charging_bays must be at least 1"),
        (0.0 <= s.slip_probability < 1.0, "slip_probability must be in [0, 1)"),
        (s.risk_lambda >= 0.0, "risk_lambda must be >= 0"),
        (s.adversary_search_depth >= 1, "adversary_search_depth must be >= 1"),
        (s.parcels_per_day >= 1 and s.stress_test_parcels >= 1, "parcel counts must be positive"),
        (s.slot_length > 0, "slot_length must be positive"),
    ]
    for ok, msg in rules:
        if not ok:
            raise ValueError(msg)


def build_world(settings: ProjectSettings) -> GridWorld:
    """The OEL city with the project's live values (slip, rival type and depth)."""
    world = GridWorld.from_config()
    world.slip_probability = settings.slip_probability
    world.adversary_type = settings.adversary
    world.adversary_depth = settings.adversary_search_depth
    return world


def save_result(name: str, data: dict[str, Any], settings: ProjectSettings | None = None) -> Path:
    """Write a stamped JSON result under experiments/results/project/."""
    PROJECT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"stamp": stamp(), **({"settings": settings.to_dict()} if settings else {}), **data}
    path = PROJECT_RESULTS_DIR / name
    path.write_text(json.dumps(_safe(payload), indent=2), encoding="utf-8")
    return path


def load_result(name: str) -> dict[str, Any]:
    return json.loads((PROJECT_RESULTS_DIR / name).read_text(encoding="utf-8"))


def _safe(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_safe(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    if isinstance(x, float) and x != x:
        return None
    return x
