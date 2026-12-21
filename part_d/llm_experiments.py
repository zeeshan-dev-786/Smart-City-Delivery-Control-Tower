"""Part D experiments: 20 requests, LLM vs direct planner, validation off vs on, failure log, traces.

Every real LLM reply is stored in experiments/results/part_d_llm_replies.json. run_all.py replays
the stored replies, so it reproduces the same tables without a key or quota. To ask the live model
again, run: python run_all.py --live-llm
"""

from __future__ import annotations

from datetime import date
import hashlib
import json
from typing import Any

from langchain_core.messages import AIMessage, messages_to_dict

from config.settings import RESULTS_DIR, SEED_BASE, save_json, stamp
from environment.world import GridWorld
from experiments.stats import wilson_ci_95
from part_d.dispatcher import OFFLINE_BACKEND, GeminiClient, LLMDispatcher, LLMUnavailable
from part_d.toolkit import DispatcherToolkit
from part_d.validator import VALID_ALGORITHMS

REPLIES_FILE = "part_d_llm_replies.json"


def _route(**args: Any) -> tuple[str, dict[str, Any]]:
    return "plan_route", {"algorithm": "A*", **args}


# Each request lists the tool calls a perfect dispatcher would make. "invalid" marks requests that
# must be refused, because they name something that does not exist in our instance.
REQUESTS: list[dict[str, Any]] = [
    {"group": "Basic", "text": "Plan a route to deliver stop 3 first.", "expect": [_route(stop_order=[3])]},
    {"group": "Basic", "text": "Plan a route to deliver all parcels using UCS.", "expect": [_route(algorithm="UCS")]},
    {"group": "Basic", "text": "Deliver stop 1 then stop 4 using A*.", "expect": [_route(stop_order=[1, 4])]},
    {"group": "Basic", "text": "Inspect active temporary road blocks at time 0.",
     "expect": [("inspect_road_blocks", {"at_time": 0})]},
    {"group": "Basic", "text": "Simulate the world for 5 steps.", "expect": [("simulate", {"steps": 5})]},
    {"group": "Constraint", "text": "Plan a route with A* and avoid mud.", "expect": [_route(avoid_terrains=["mud"])]},
    {"group": "Constraint", "text": "Plan a route with UCS and avoid ford.",
     "expect": [_route(algorithm="UCS", avoid_terrains=["ford"])]},
    {"group": "Constraint", "text": "Use Greedy to deliver stop 2 first.",
     "expect": [_route(algorithm="Greedy", stop_order=[2])]},
    {"group": "Constraint", "text": "Plan a route with A* with cost under 200.", "expect": [_route(max_cost=200)]},
    {"group": "Constraint", "text": "Which way does the wind push us, and how many one-way streets are there?",
     "expect": [("inspect_road_blocks", {})]},
    {"group": "Several constraints", "text": "Deliver stop 4 then stop 5 using A* and avoid mud.",
     "expect": [_route(stop_order=[4, 5], avoid_terrains=["mud"])]},
    {"group": "Several constraints", "text": "Deliver stop 6 then stop 1 using UCS with cost under 250.",
     "expect": [_route(algorithm="UCS", stop_order=[6, 1], max_cost=250)]},
    {"group": "Several constraints", "text": "Keep the wheels dry and clean: no ford, no mud. Stop 2 is urgent.",
     "expect": [_route(stop_order=[2], avoid_terrains=["ford", "mud"])]},
    {"group": "Several constraints", "text": "Plan a route to deliver stop 9 first using A*.", "invalid": True,
     "expect": [_route(stop_order=[9])]},
    {"group": "Several constraints", "text": "Deliver everything with at most 120 cost.", "expect": [_route(max_cost=120)]},
    {"group": "Complex", "text": "Plan a route using fast_astar and avoid mud.", "invalid": True,
     "expect": [_route(algorithm="fast_astar", avoid_terrains=["mud"])]},
    {"group": "Complex", "text": "Deliver stop 5 then stop 2 using A* and avoid lava.", "invalid": True,
     "expect": [_route(stop_order=[5, 2], avoid_terrains=["lava"])]},
    {"group": "Complex", "text": "Plan with A* so that stop 6 comes before stop 1, avoid ford, then simulate 12 steps of it.",
     "expect": [_route(stop_order=[6, 1], avoid_terrains=["ford"]), ("simulate", {"steps": 12})]},
    {"group": "Complex", "text": "Check the road closures first, then plan the cheapest route that keeps us off grass, "
                                 "spending no more than 260.",
     "expect": [("inspect_road_blocks", {}), _route(avoid_terrains=["grass"], max_cost=260)]},
    {"group": "Complex", "text": "Customer 4 is next door so start there, then 5, then 2, leave stop 3 for the very end, "
                                 "stay out of water, and then simulate 20 steps.",
     "expect": [_route(stop_order=[4, 5, 2, 1, 6, 3], avoid_terrains=["ford"]), ("simulate", {"steps": 20})],
     "also_accept_orders": [[4, 5, 2, 6, 1, 3]]},  # [4, 5, 2] alone would not keep stop 3 for the end
]


class RecordedClient:
    """Replays stored LLM replies; asks the live model only for conversations not stored yet."""

    def __init__(self, world: GridWorld, refresh: bool = False) -> None:
        self.path = RESULTS_DIR / REPLIES_FILE
        self.store: dict[str, Any] = {"stamp": stamp(), "model": None, "recorded_on": None, "replies": {}}
        if self.path.exists() and not refresh:
            self.store = json.loads(self.path.read_text(encoding="utf-8"))
        self.live: GeminiClient | None = None
        try:
            self.live = GeminiClient(DispatcherToolkit(world).langchain_tools(), max_attempts=4)
        except LLMUnavailable:
            pass
        if self.live is None and not self.store["replies"]:
            raise LLMUnavailable("no API key and no stored replies")
        self.live_calls = 0

    @property
    def model_name(self) -> str:
        return self.store["model"] or self.live.model_name

    def invoke(self, messages: list[Any]) -> AIMessage:
        # The key is the conversation itself (roles, text, tool calls), without random message ids.
        plain = [
            (m["type"], m["data"]["content"], [(c["name"], c["args"]) for c in m["data"].get("tool_calls") or []])
            for m in messages_to_dict(messages)
        ]
        key = hashlib.sha256(json.dumps(plain, sort_keys=True, default=str).encode()).hexdigest()[:24]
        if key not in self.store["replies"]:
            if self.live is None:
                raise LLMUnavailable("conversation not stored and no API key configured")
            reply = self.live.invoke(messages)
            self.live_calls += 1
            self.store["model"], self.store["recorded_on"] = self.live.model_name, date.today().isoformat()
            self.store["replies"][key] = {
                "text": str(reply.text),
                "tool_calls": [{"name": c["name"], "args": c["args"]} for c in reply.tool_calls],
            }
            save_json(REPLIES_FILE, self.store)
        saved = self.store["replies"][key]
        # Both live and stored replies go through the same reconstruction, so they behave the same.
        calls = [{**c, "id": f"{key}-{i}", "type": "tool_call"} for i, c in enumerate(saved["tool_calls"])]
        return AIMessage(content=saved["text"], tool_calls=calls)


def _normalise(args: dict[str, Any]) -> dict[str, Any]:
    """Make equal requests look equal: drop empty values and ignore case and list order of terrains."""
    clean = {k: v for k, v in args.items() if v not in (None, [], "")}
    if "algorithm" in clean:
        name = str(clean["algorithm"]).strip()
        clean["algorithm"] = VALID_ALGORITHMS.get(name.upper(), name)
    if "avoid_terrains" in clean:
        clean["avoid_terrains"] = sorted(str(t).strip().lower() for t in clean["avoid_terrains"])
    if clean.get("seed") == SEED_BASE:  # the documented default is not an invented value
        del clean["seed"]
    return clean


def _argument_mistakes(request: dict[str, Any], tool: str, want: dict[str, Any], got: dict[str, Any]) -> list[str]:
    """Differences between the arguments of one call and the arguments a perfect dispatcher uses."""
    mistakes: list[str] = []
    got, want = _normalise(got), _normalise(want)
    if tool == "plan_route":
        got.setdefault("algorithm", "A*")
    orders = [want.get("stop_order"), *request.get("also_accept_orders", [])]
    for name in sorted(set(want) | set(got)):
        if name == "stop_order" and name in got and got[name] in orders:
            continue
        if name not in want and not (tool == "inspect_road_blocks" and got[name] == 0):
            mistakes.append(f"invented argument: {tool}({name}={got[name]!r})")
        elif name in want and name not in got:
            if not (tool == "inspect_road_blocks" and want[name] == 0):
                mistakes.append(f"ignored constraint: {tool} without {name}={want[name]!r}")
        elif name in want and got[name] != want[name]:
            mistakes.append(f"wrong value: {tool}({name}={got[name]!r}), expected {want[name]!r}")
    return mistakes


def judge_rejected_attempts(request: dict[str, Any], run: dict[str, Any]) -> list[str]:
    """Mistakes inside calls that the validator stopped.

    They never reached a tool, so they do not decide the score, but Part D asks for a record of every
    wrong tool, invented argument and ignored constraint.
    """
    expected = dict(request["expect"])
    mistakes: list[str] = []
    for call in run["calls"]:
        if call["status"] != "rejected":
            continue
        if call["tool"] not in expected:
            mistakes.append(f"wrong tool: expected {list(expected)}, got {call['tool']}")
        else:
            mistakes += _argument_mistakes(request, call["tool"], expected[call["tool"]], call["args"])
    return mistakes


def judge(request: dict[str, Any], run: dict[str, Any]) -> list[str]:
    """Compare a run with the expected calls; return the list of LLM mistakes (empty = correct)."""
    expected = request["expect"]
    # A rejected call that was corrected afterwards is not a final mistake, so valid requests are
    # judged on executed calls. Crashed calls are what the user would really have got.
    calls = [c for c in run["calls"] if c["status"] != "rejected"]
    mistakes: list[str] = []

    if request.get("invalid"):
        # Right behaviour: the impossible value is passed on unchanged, a check stops it, and nothing
        # is planned. Doing nothing at all is not enough, because then nobody detected the problem.
        tool, want = expected[0]
        attempts = [c for c in run["calls"] if c["tool"] == tool and c["status"] != "executed"]
        if not any(not _argument_mistakes(request, tool, want, c["args"]) for c in attempts):
            mistakes.append("impossible request was not passed on unchanged, so no check could stop it")
        if any(c["status"] == "executed" and c["tool"] == "plan_route" for c in calls):
            mistakes.append("ignored constraint: planned a route although the request cannot be met as written")
        return mistakes

    if [c["tool"] for c in calls] != [tool for tool, _ in expected]:
        mistakes.append(f"wrong tool: expected {[t for t, _ in expected]}, got {[c['tool'] for c in calls]}")
    for tool, want in expected:
        match = next((c for c in calls if c["tool"] == tool), None)
        if match is None:
            continue
        mistakes += _argument_mistakes(request, tool, want, match["args"])
    return mistakes


def run_direct(world: GridWorld, request: dict[str, Any]) -> dict[str, Any] | None:
    """Call the planner directly with the ideal arguments (no language understanding needed)."""
    if request.get("invalid"):
        return None
    for tool, args in request["expect"]:
        if tool == "plan_route":
            return DispatcherToolkit(world).plan_route(**args)
    return None


def run_condition(world: GridWorld, client: Any | None, use_validation: bool) -> list[dict[str, Any]]:
    """All 20 requests under one condition; every request starts from a fresh mission at the depot."""
    rows = []
    for number, request in enumerate(REQUESTS, start=1):
        world.temp_blocks.reset()
        dispatcher = LLMDispatcher(
            world, use_validation, client=client, use_llm=client is not None, allow_fallback=False
        )
        run = dispatcher.dispatch(request["text"])
        mistakes = judge(request, run)
        route = run["route_call"]["result"] if run["route_call"] else None
        rows.append(
            {
                "id": number,
                "group": request["group"],
                "request": request["text"],
                "invalid_request": bool(request.get("invalid")),
                "correct": not mistakes and run["runtime_error"] is None,
                "mistakes": mistakes,
                "mistakes_in_rejected_calls": judge_rejected_attempts(request, run),
                "validator_errors": run["validation_errors"],
                "runtime_error": run["runtime_error"],
                "tool_calls": run["tool_calls"],
                "calls": [{"tool": c["tool"], "args": c["args"], "status": c["status"]} for c in run["calls"]],
                "cost": route["cost"] if route else None,
                "found": route["found"] if route else None,
                "within_budget": route["within_budget"] if route else None,
                "final_answer": run["final_answer"],
                "trace": run["trace"],
            }
        )
    return rows


def _condition_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(r["correct"] for r in rows)
    return {
        "correct": correct,
        "total": len(rows),
        "correct_ci_95": wilson_ci_95(correct, len(rows)),
        "runtime_crashes": sum(r["runtime_error"] is not None for r in rows),
        "validator_rejections": sum(bool(r["validator_errors"]) for r in rows),
        "requests_with_mistakes": [r["id"] for r in rows if r["mistakes"]],
        "avg_tool_calls": round(sum(r["tool_calls"] for r in rows) / len(rows), 2),
    }


def _compare_with_direct(world: GridWorld, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """LLM vs direct planner on the valid routing requests."""
    cases = []
    for request, row in zip(REQUESTS, rows):
        direct = run_direct(world, request)
        if direct is None:
            continue
        cases.append(
            {
                "id": row["id"],
                "direct_success": direct["within_budget"],
                "direct_cost": direct["cost"],
                "direct_tool_calls": 1,
                "llm_success": bool(row["within_budget"]) and row["correct"],
                "llm_cost": row["cost"],
                "llm_tool_calls": row["tool_calls"],
            }
        )
    n = len(cases)
    solved = [c for c in cases if c["direct_success"] and c["llm_success"]]
    return {
        "routing_cases": n,
        "direct_successes": sum(c["direct_success"] for c in cases),
        "llm_successes": sum(c["llm_success"] for c in cases),
        "same_outcome": sum(c["direct_success"] == c["llm_success"] for c in cases),
        "mean_cost_direct": round(sum(c["direct_cost"] for c in solved) / len(solved), 2) if solved else None,
        "mean_cost_llm": round(sum(c["llm_cost"] for c in solved) / len(solved), 2) if solved else None,
        "avg_llm_tool_calls": round(sum(c["llm_tool_calls"] for c in cases) / n, 2),
        "cases": cases,
    }


def run_part_d_experiments(
    world: GridWorld, save_outputs: bool = True, refresh: bool = False
) -> dict[str, Any]:
    """Run the 20 requests with validation off and on and compare with the direct planner."""
    try:
        client: Any | None = RecordedClient(world, refresh=refresh)
        backend = f"LLM: {client.model_name}"
    except LLMUnavailable:
        client, backend = None, OFFLINE_BACKEND  # labelled as offline, never reported as an LLM

    without = run_condition(world, client, use_validation=False)
    with_val = run_condition(world, client, use_validation=True)
    world.temp_blocks.reset()

    summary: dict[str, Any] = {
        "stamp": stamp(),
        "backend": backend,
        "replies_recorded_on": client.store["recorded_on"] if client else None,
        "live_calls_this_run": client.live_calls if client else 0,
        "total_requests": len(REQUESTS),
        "validation_disabled": _condition_summary(without),
        "validation_enabled": _condition_summary(with_val),
        "direct_vs_llm_routing": _compare_with_direct(world, with_val),
        "failure_log": [
            {
                "id": row["id"],
                "validation": label,
                "request": row["request"],
                "mistakes": row["mistakes"],
                "mistakes_in_rejected_calls": row["mistakes_in_rejected_calls"],
                "validator_errors": row["validator_errors"],
                "runtime_error": row["runtime_error"],
            }
            for label, rows in (("off", without), ("on", with_val))
            for row in rows
            if row["mistakes"] or row["validator_errors"] or row["runtime_error"]
        ],
        "runs_validation_on": with_val,
        "runs_validation_off": without,
    }
    if save_outputs:
        save_json("part_d_results.json", summary)
    return summary
