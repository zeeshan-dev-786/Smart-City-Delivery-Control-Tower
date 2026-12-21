"""Task 4: check every argument the LLM produced BEFORE a tool runs.

A call is rejected (and the tool never runs) when an argument is unknown, missing, of the wrong
type or outside what exists in our instance. The LLM then gets the errors back and must explain
the problem to the user instead of guessing a replacement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from project.city import CORRIDORS
from project.settings import ProjectSettings
from task4_tower.tools import REASONS

ALLOWED = {
    "plan_route": {"stop_order", "van", "risk_aware"},
    "simulate": {"slots", "config"},
    "reschedule": {"reason", "from_slot", "closed_corridor", "depot_outage_slots", "broken_van"},
    "query_risk": {"corridor", "rain", "rush_hour", "roadworks"},
}
REQUIRED = {"plan_route": {"stop_order"}, "simulate": {"slots"}, "reschedule": {"reason"}, "query_risk": {"corridor"}}


@dataclass
class Check:
    valid: bool
    errors: list[str] = field(default_factory=list)
    clean: dict[str, Any] = field(default_factory=dict)


def _int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) or (isinstance(x, float) and x.is_integer())


def validate(tool: str, args: dict[str, Any], s: ProjectSettings, n_stops: int) -> Check:
    if tool not in ALLOWED:
        return Check(False, [f"Unknown tool '{tool}'. Tools: {sorted(ALLOWED)}."])
    args = {k: v for k, v in args.items() if v is not None}
    errors = [f"Unknown argument '{k}' for {tool}." for k in args if k not in ALLOWED[tool]]
    errors += [f"Missing argument '{k}' for {tool}." for k in REQUIRED[tool] if k not in args]
    clean = dict(args)
    H, F = s.horizon_slots, s.fleet_size

    def in_range(name: str, lo: int, hi: int) -> None:
        if name in args:
            if not _int(args[name]) or not lo <= int(args[name]) <= hi:
                errors.append(f"{name} must be a whole number from {lo} to {hi}, got {args[name]!r}.")
            else:
                clean[name] = int(args[name])

    def corridor(name: str) -> None:
        if name in args:
            v = str(args[name]).strip().lower()
            if v not in CORRIDORS:
                errors.append(f"{name} must be one of {list(CORRIDORS)}, got {args[name]!r}.")
            else:
                clean[name] = v

    if tool == "plan_route":
        stops = args.get("stop_order")
        if stops is not None:
            if not isinstance(stops, list) or not stops or not all(_int(x) for x in stops):
                errors.append(f"stop_order must be a non-empty list of stop numbers, got {stops!r}.")
            else:
                bad = [int(x) for x in stops if not 1 <= int(x) <= n_stops]
                if bad:
                    errors.append(f"Stops {bad} do not exist; stops are numbered 1 to {n_stops}.")
                if len(set(stops)) != len(stops):
                    errors.append("stop_order lists a stop twice.")
                clean["stop_order"] = [int(x) for x in stops]
        in_range("van", 1, F)
        if "risk_aware" in args and not isinstance(args["risk_aware"], bool):
            errors.append("risk_aware must be true or false.")
    elif tool == "simulate":
        in_range("slots", 1, H)
        if "config" in args and str(args["config"]).upper() not in ("C0", "C1", "C2"):
            errors.append(f"config must be C0, C1 or C2, got {args['config']!r}.")
        elif "config" in args:
            clean["config"] = str(args["config"]).upper()
    elif tool == "reschedule":
        if "reason" in args and args["reason"] not in REASONS:
            errors.append(f"reason must be one of {list(REASONS)}, got {args['reason']!r}.")
        in_range("from_slot", 1, H)
        corridor("closed_corridor")
        in_range("broken_van", 1, F)
        slots = args.get("depot_outage_slots")
        if slots is not None:
            if not isinstance(slots, list) or not all(_int(x) and 1 <= int(x) <= H for x in slots):
                errors.append(f"depot_outage_slots must list slots from 1 to {H}, got {slots!r}.")
            else:
                clean["depot_outage_slots"] = [int(x) for x in slots]
    elif tool == "query_risk":
        corridor("corridor")
        for name in ("rain", "rush_hour", "roadworks"):
            if name in args and not isinstance(args[name], bool):
                errors.append(f"{name} must be true, false or null.")
    return Check(not errors, errors, clean)
