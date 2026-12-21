"""Part D: Argument validation layer checking LLM-generated tool arguments against the instance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from environment.world import GridWorld

VALID_ALGORITHMS = {
    "BFS": "BFS", "UCS": "UCS", "DLS": "DLS", "IDS": "IDS", "GREEDY": "Greedy", "A*": "A*", "ASTAR": "A*",
}
VALID_TERRAINS = ("road", "grass", "mud", "ford")
ALLOWED_ARGS = {
    "plan_route": {"algorithm", "stop_order", "avoid_terrains", "max_cost"},
    "simulate": {"steps", "seed"},
    "inspect_road_blocks": {"at_time"},
}
MAX_SIMULATION_STEPS = 200


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str]
    sanitized_args: dict[str, Any]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)  # bool is a subclass of int


def validate_tool_call(
    tool_name: str,
    args: dict[str, Any],
    world: GridWorld,
    delivered: Iterable[tuple[int, int]] = (),
) -> ValidationResult:
    """Check the tool name and every argument; return cleaned arguments or a list of errors."""
    if tool_name not in ALLOWED_ARGS:
        return ValidationResult(False, [f"Unknown tool '{tool_name}'. Tools: {sorted(ALLOWED_ARGS)}."], {})

    errors: list[str] = []
    clean = {key: value for key, value in args.items() if value is not None}
    unknown = sorted(set(clean) - ALLOWED_ARGS[tool_name])
    if unknown:
        errors.append(f"{tool_name} has no argument(s) {unknown}.")

    if tool_name == "plan_route":
        errors += _check_plan_route(clean, world, set(delivered))
    elif tool_name == "simulate":
        steps = clean.get("steps", 5)
        if not _is_int(steps) or not 1 <= steps <= MAX_SIMULATION_STEPS:
            errors.append(f"steps must be an integer from 1 to {MAX_SIMULATION_STEPS}, got {steps!r}.")
        if not _is_int(clean.get("seed", 0)) or clean.get("seed", 0) < 0:
            errors.append("seed must be a non-negative integer.")
    else:
        at_time = clean.get("at_time", 0)
        if not _is_int(at_time) or at_time < 0:
            errors.append(f"at_time must be a non-negative integer, got {at_time!r}.")

    return ValidationResult(not errors, errors, clean)


def _check_plan_route(clean: dict[str, Any], world: GridWorld, delivered: set[tuple[int, int]]) -> list[str]:
    errors: list[str] = []
    algorithm = str(clean.get("algorithm", "A*")).strip().upper()
    if algorithm in VALID_ALGORITHMS:
        clean["algorithm"] = VALID_ALGORITHMS[algorithm]
    else:
        errors.append(
            f"Unknown algorithm '{clean['algorithm']}'. Valid: {sorted(set(VALID_ALGORITHMS.values()))}."
        )

    order = clean.get("stop_order", [])
    n_stops = len(world.delivery_stops)
    if not isinstance(order, list) or not all(_is_int(x) for x in order):
        errors.append("stop_order must be a list of integer stop numbers.")
    else:
        bad = [x for x in order if not 1 <= x <= n_stops]
        if bad:
            errors.append(f"Stop numbers {bad} do not exist; valid stops are 1 to {n_stops}.")
        if len(set(order)) != len(order):
            errors.append("stop_order contains the same stop twice.")
        done = [x for x in order if 1 <= x <= n_stops and world.delivery_stops[x - 1] in delivered]
        if done:
            errors.append(f"Stops {done} have already been delivered.")

    avoid = clean.get("avoid_terrains", [])
    if not isinstance(avoid, list):
        errors.append("avoid_terrains must be a list of terrain names.")
    else:
        names = [str(t).strip().lower() for t in avoid]
        bad_names = [t for t in names if t not in VALID_TERRAINS]
        if bad_names:
            errors.append(f"Unknown terrain(s) {bad_names}. Valid: {list(VALID_TERRAINS)}.")
        elif names:
            clean["avoid_terrains"] = names

    max_cost = clean.get("max_cost")
    if max_cost is not None and (
        isinstance(max_cost, bool) or not isinstance(max_cost, (int, float)) or max_cost <= 0
    ):
        errors.append(f"max_cost must be a positive number, got {max_cost!r}.")
    return errors
