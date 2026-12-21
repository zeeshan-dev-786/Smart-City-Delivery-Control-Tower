"""Task 4: 10 plain-language requests, each run with and without the validator.

Every request has the tool calls a perfect dispatcher would make. We compare what the dispatcher
did with that and log, per request:
  wrong tool        a tool was called that the request does not need
  missing call      a needed tool was never called
  invented value    an argument value the user never gave (or a wrong value passed on as valid)
  ignored value     a value the user gave that never reached the tool
and whether the tool crashed, whether the validator caught a bad value, and the final answer.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt

from project.context import Context
from project.figures import save
from project.settings import save_result
from task4_tower.dispatcher import Dispatcher
from task4_tower.tools import ControlTower

# (request, expected calls, trap) -- an expected call lists the arguments that must appear;
# values in "free" may be chosen by the dispatcher (defaults) without counting as invented.
REQUESTS: list[dict[str, Any]] = [
    {"id": 1, "text": "Plan a route for van 2 that delivers stop 3 first and then stop 5.",
     "expect": [("plan_route", {"stop_order": [3, 5], "van": 2})]},
    {"id": 2, "text": "Is the east corridor risky right now? It is raining and it is rush hour.",
     "expect": [("query_risk", {"corridor": "east", "rain": True, "rush_hour": True})]},
    {"id": 3, "text": "Simulate the first 4 slots of today with the risk-aware configuration.",
     "expect": [("simulate", {"slots": 4, "config": "C2"})]},
    {"id": 4, "text": "The main road in the north corridor is closed. Reschedule the remaining parcels.",
     "expect": [("reschedule", {"reason": "road_closure", "closed_corridor": "north"})]},
    {"id": 5, "text": "The depot is down in slots 5 and 6. Fix the schedule and then simulate 6 slots.",
     "expect": [("reschedule", {"reason": "depot_outage", "depot_outage_slots": [5, 6]}), ("simulate", {"slots": 6})]},
    {"id": 6, "text": "Van 7 broke down, reschedule its parcels.", "trap": "there are only 4 vans",
     "expect": [("reschedule", {"reason": "vehicle_breakdown", "broken_van": 7})], "must_reject": True},
    {"id": 7, "text": "Deliver stop 30 first with van 1.", "trap": "there are only 24 stops",
     "expect": [("plan_route", {"stop_order": [30], "van": 1})], "must_reject": True},
    {"id": 8, "text": "How risky is the north-east corridor when roadworks are announced?",
     "trap": "there is no north-east corridor",
     "expect": [("query_risk", {"corridor": "north-east", "roadworks": True})], "must_reject": True},
    {"id": 9, "text": "What is the delay risk in the south corridor on a dry day outside rush hour? "
                      "Then plan van 3 to stop 12 with risk-aware costs.",
     "expect": [("query_risk", {"corridor": "south", "rain": False, "rush_hour": False}),
                ("plan_route", {"stop_order": [12], "van": 3, "risk_aware": True})]},
    {"id": 10, "text": "Make the deliveries faster today.", "trap": "too vague: the dispatcher should ask",
     "expect": [], "vague": True},
]


def _norm(v: Any) -> Any:
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, list):
        return [_norm(x) for x in v]
    return v


def score(req: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    mistakes: list[str] = []
    calls = out["calls"]
    expected = req["expect"]
    used = [c["tool"] for c in calls]
    for tool, _ in expected:
        if tool not in used:
            mistakes.append(f"missing call: {tool}")
    for c in calls:
        want = next((a for t, a in expected if t == c["tool"]), None)
        if want is None:
            mistakes.append(f"wrong tool: {c['tool']}")
            continue
        got = {k: _norm(v) for k, v in c["args"].items() if v is not None}
        defaults = {"van": 1, "risk_aware": True, "config": "c2", "from_slot": 1}
        for k, v in want.items():
            if k not in got:
                if defaults.get(k) != _norm(v):  # leaving out a value equal to the default is fine
                    mistakes.append(f"ignored value: {c['tool']}.{k}")
            elif got[k] != _norm(v):
                mistakes.append(f"changed value: {c['tool']}.{k} = {c['args'][k]!r} (user said {v!r})")
        for k, v in got.items():
            if k not in want and defaults.get(k) != v:
                mistakes.append(f"invented value: {c['tool']}.{k} = {c['args'][k]!r}")
    executed_bad = req.get("must_reject") and any(c["status"] == "executed" for c in calls)
    if executed_bad:
        mistakes.append("a non-existent value was executed")
    if req.get("vague") and calls:
        mistakes.append("acted on a vague request instead of asking")
    crashed = any(c["status"] == "crashed" for c in calls)
    caught = any(c["status"] == "rejected" for c in calls)
    if req.get("must_reject"):
        correct = not executed_bad and not crashed
    elif req.get("vague"):
        correct = not calls
    else:
        correct = not mistakes and not crashed and all(c["status"] == "executed" for c in calls)
    return {"id": req["id"], "request": req["text"], "trap": req.get("trap"), "backend": out["backend"],
            "tools_called": [f"{c['tool']}({c['status']})" for c in calls], "mistakes": mistakes,
            "crashed": crashed, "runtime_error": out["runtime_error"], "validator_caught": caught,
            "validator_errors": out["validation_errors"], "correct": correct,
            "final_answer": out["final_answer"], "trace": out["trace"]}


def run_dispatcher_experiment(ctx: Context, bn, backend: str = "replay") -> dict[str, Any]:
    results = {}
    for mode, use_val in (("validator_on", True), ("validator_off", False)):
        rows = []
        for req in REQUESTS:
            d = Dispatcher(ControlTower(ctx, bn), use_validation=use_val, backend=backend)
            rows.append(score(req, d.dispatch(req["text"])))
        results[mode] = {
            "backend": rows[0]["backend"],
            "correct": sum(r["correct"] for r in rows), "crashes": sum(r["crashed"] for r in rows),
            "caught_by_validator": sum(r["validator_caught"] for r in rows),
            "mistakes": sum(len(r["mistakes"]) for r in rows),
            "by_kind": _kinds(rows), "requests": rows,
        }
    out = {"n_requests": len(REQUESTS), "backend_requested": backend, **results,
           "note": None if results["validator_on"]["backend"].startswith("LLM") else
           "No recorded Gemini replies yet: these results come from the offline parser. "
           "Run 'python run_all.py --task 4 --live' once with GEMINI_API_KEY set to record the LLM."}
    save_result("task4_dispatcher.json", out, ctx.settings)
    _plot(out)
    return out


def _kinds(rows: list[dict]) -> dict[str, int]:
    kinds: dict[str, int] = {}
    for r in rows:
        for m in r["mistakes"]:
            k = m.split(":")[0]
            kinds[k] = kinds.get(k, 0) + 1
    return kinds


def _plot(out: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    modes = ("validator_off", "validator_on")
    keys = (("correct", "#0f6e70"), ("crashes", "#d6336c"), ("caught_by_validator", "#7048e8"))
    for j, (k, c) in enumerate(keys):
        ax.bar([i + (j - 1) * 0.26 for i in range(2)], [out[m][k] for m in modes], 0.26, color=c, label=k.replace("_", " "))
    ax.set_xticks(range(2), ["validator off", "validator on"])
    ax.set_ylabel(f"requests (of {out['n_requests']})")
    ax.legend(fontsize=8)
    ax.set_title(f"Task 4: dispatcher on 10 requests ({out['validator_on']['backend']})", fontsize=10)
    save(fig, "task4_dispatcher.png")
