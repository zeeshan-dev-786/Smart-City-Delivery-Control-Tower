"""Task 4: the LLM dispatcher. Thought -> Action (tool) -> validator -> Observation, up to 5 rounds.

Backends, always named in the results so they are never mixed up:
* "LLM: <model>"   live Gemini through LangChain, or a stored reply of it (replay);
* "offline parser" a small rule-based parser, used when no LLM reply is available.

Every live Gemini reply is stored in experiments/results/project/task4_llm_replies.json, keyed by
the conversation so far. run_all.py replays the stored replies, so the results can be reproduced
without an API key; ``--live`` records new ones.
"""

from __future__ import annotations

from datetime import date
import hashlib
import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, messages_to_dict

from config.settings import stamp
from part_d.dispatcher import GeminiClient, LLMUnavailable
from project.city import CORRIDORS
from project.settings import PROJECT_RESULTS_DIR
from task4_tower.tools import ControlTower
from task4_tower.validator import validate

MAX_ROUNDS = 5
OFFLINE = "offline parser"
REPLIES = PROJECT_RESULTS_DIR / "task4_llm_replies.json"

SYSTEM = """You are the dispatcher of a parcel delivery company's control tower in a grid city.
You never compute routes, schedules or probabilities yourself: you call tools.

Facts: {fleet} vans numbered 1 to {fleet}; customer stops numbered 1 to {stops}; {slots} time
slots per day numbered 1 to {slots}; corridors: north, east, south, west.

Rules:
1. Put your reasoning in the "thought" argument of every call.
2. Copy every value from the user's words into the arguments. Never invent a value the user did
   not give (use the tool's default by leaving the argument out).
3. Pass numbers and names exactly as the user wrote them, even if they look wrong; a validator
   checks them. Never silently replace a wrong value.
4. If a call is rejected, do not retry with a guessed value: tell the user what is wrong.
5. For several requests, call the tools one after the other in the user's order.
6. If the request is too vague to choose a tool and its values, ask the user instead of calling a tool.
7. Finish with one or two sentences based only on the observations."""


class RecordedGemini:
    """Replays stored Gemini replies; asks the live model only for conversations not stored yet."""

    def __init__(self, tools, live: bool) -> None:
        self.store = {"stamp": stamp(), "model": None, "recorded_on": None, "replies": {}}
        if REPLIES.exists():
            self.store = json.loads(REPLIES.read_text(encoding="utf-8"))
        self.live = None
        if live:
            self.live = GeminiClient(tools, max_attempts=4)  # raises LLMUnavailable without a key
        if self.live is None and not self.store["replies"]:
            raise LLMUnavailable("no stored Gemini replies (run: python run_all.py --task 4 --live)")
        self.model_name = self.store["model"] or (self.live.model_name if self.live else "?")

    def invoke(self, messages) -> AIMessage:
        # Key on the request and the tool calls, not on tool outputs: reschedule/simulate run a time-limited CSP,
        # so their observations differ between machines and a stored reply would never be found again.
        plain = [(m["type"], "" if m["type"] == "tool" else m["data"]["content"],
                  [(c["name"], c["args"]) for c in m["data"].get("tool_calls") or []])
                 for m in messages_to_dict(messages)]
        key = hashlib.sha256(json.dumps(plain, sort_keys=True, default=str).encode()).hexdigest()[:24]
        if key not in self.store["replies"]:
            if self.live is None:
                raise LLMUnavailable("this conversation was never recorded")
            reply = self.live.invoke(messages)
            self.store["model"], self.store["recorded_on"] = self.live.model_name, date.today().isoformat()
            self.store["replies"][key] = {"text": str(reply.text),
                                          "tool_calls": [{"name": c["name"], "args": c["args"]} for c in reply.tool_calls]}
            REPLIES.parent.mkdir(parents=True, exist_ok=True)
            REPLIES.write_text(json.dumps(self.store, indent=1, default=str), encoding="utf-8")
            self.model_name = self.live.model_name
        saved = self.store["replies"][key]
        calls = [{**c, "id": f"{key}-{i}", "type": "tool_call"} for i, c in enumerate(saved["tool_calls"])]
        return AIMessage(content=saved["text"], tool_calls=calls)


def parse_offline(request: str) -> list[tuple[str, dict[str, Any]]]:
    """Rule-based stand-in for the LLM: copies values from the text; checking is the validator's job."""
    low = request.lower()
    calls: list[tuple[str, dict[str, Any]]] = []
    corridor = re.search(r"\b(north-east|north-west|south-east|south-west|north|east|south|west)\b", low)
    if re.search(r"\brisk|risky|delay", low) and corridor:
        args: dict[str, Any] = {"corridor": corridor.group(1)}
        if "rain" in low:
            args["rain"] = not re.search(r"no rain|not rain|dry|clear", low)
        if "clear day" in low or "dry" in low:
            args["rain"] = False
        if "rush" in low:
            args["rush_hour"] = not re.search(r"without rush|no rush|not rush|outside rush", low)
        if "roadwork" in low:
            args["roadworks"] = True
        calls.append(("query_risk", args))
    if re.search(r"reschedul|fix the schedule|new schedule|broke", low):
        args = {"reason": "other"}
        if "closed" in low or "closure" in low:
            args["reason"] = "road_closure"
            if corridor:
                args["closed_corridor"] = corridor.group(1)
        if "depot" in low:
            args["reason"] = "depot_outage"
            found = re.search(r"slots?\s+([\d,\s]+(?:and\s+\d+)?)", low)  # "slots 5 and 6"
            args["depot_outage_slots"] = [int(x) for x in re.findall(r"\d+", found.group(1))] if found else None
        van = re.search(r"van\s+(\d+)\s+(?:broke|is broken|has broken)", low)
        if van:
            args["reason"], args["broken_van"] = "vehicle_breakdown", int(van.group(1))
        calls.append(("reschedule", {k: v for k, v in args.items() if v is not None}))
    stops = [int(x) for x in re.findall(r"stop\s*(\d+)", low)]
    if stops and re.search(r"plan|deliver|route", low):
        args = {"stop_order": stops}
        van = re.search(r"van\s+(\d+)", low)
        if van:
            args["van"] = int(van.group(1))
        calls.append(("plan_route", args))
    sim = re.search(r"simulat\w*\s+(?:the\s+)?(?:first\s+)?(\d+)\s+slots?", low)
    if sim:
        args = {"slots": int(sim.group(1))}
        if "risk-aware" in low or "risk aware" in low:
            args["config"] = "C2"
        calls.append(("simulate", args))
    return calls


class Dispatcher:
    def __init__(self, tower: ControlTower, use_validation: bool = True, backend: str = "replay") -> None:
        """backend: 'replay' (stored Gemini replies), 'live' (record new ones) or 'offline'."""
        self.tower, self.use_validation = tower, use_validation
        self.client = None
        self.why_offline = ""
        if backend in ("replay", "live"):
            try:
                self.client = RecordedGemini(tower.langchain_tools(), live=backend == "live")
            except LLMUnavailable as exc:
                self.why_offline = str(exc)
        self.backend = f"LLM: {self.client.model_name}" if self.client else OFFLINE

    def system_prompt(self) -> str:
        s = self.tower.ctx.settings
        return SYSTEM.format(fleet=s.fleet_size, stops=len(self.tower.ctx.customers), slots=s.horizon_slots)

    def dispatch(self, request: str) -> dict[str, Any]:
        out = {"request": request, "backend": self.backend, "trace": [{"stage": "Sense", "Request": request}],
               "calls": [], "validation_errors": [], "runtime_error": None, "final_answer": ""}
        if self.client is not None:
            try:
                self._llm_loop(request, out)
                return out
            except LLMUnavailable as exc:
                out.update(backend=f"{OFFLINE} (LLM unavailable: {exc})", trace=out["trace"][:1], calls=[],
                           validation_errors=[], runtime_error=None)
        calls = parse_offline(request)
        if not calls:
            out["final_answer"] = "I could not tell which tool or values you mean. Please say what to plan, simulate, reschedule or check."
        for tool, args in calls:
            self._act(tool, args, "Copied from the request by the rule-based parser.", out)
            if out["runtime_error"]:
                break
        return out

    def _llm_loop(self, request: str, out: dict[str, Any]) -> None:
        messages: list[Any] = [SystemMessage(self.system_prompt()), HumanMessage(request)]
        for _ in range(MAX_ROUNDS):
            reply = self.client.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                out["final_answer"] = str(reply.text).strip()
                out["trace"].append({"stage": "Reason", "Final answer": out["final_answer"]})
                return
            for call in reply.tool_calls:
                args = dict(call["args"])
                thought = str(args.pop("thought", "")).strip()
                obs = self._act(call["name"], args, thought, out)
                messages.append(ToolMessage(json.dumps(obs, default=str), tool_call_id=call["id"]))
                if out["runtime_error"]:
                    return

    def _act(self, tool: str, args: dict[str, Any], thought: str, out: dict[str, Any]) -> dict[str, Any]:
        call = {"tool": tool, "args": dict(args), "status": "executed", "result": None}
        out["calls"].append(call)
        out["trace"].append({"stage": "Reason", "Thought": thought or "(none given)"})
        out["trace"].append({"stage": "Act", "Action": f"{tool}({', '.join(f'{k}={v!r}' for k, v in args.items())})"})
        if self.use_validation:
            chk = validate(tool, args, self.tower.ctx.settings, len(self.tower.ctx.customers))
            if not chk.valid:
                call["status"] = "rejected"
                out["validation_errors"] += chk.errors
                obs = {"rejected_by_validator": chk.errors}
                out["trace"].append({"stage": "Sense", "Observation": obs})
                return obs
            args = call["args"] = chk.clean
        try:
            call["result"] = self.tower.execute(tool, args)
            obs = {k: v for k, v in call["result"].items() if k != "path"}
        except Exception as exc:  # without the validator a bad value can crash a tool
            call["status"] = "crashed"
            out["runtime_error"] = f"{type(exc).__name__}: {exc}"
            obs = {"crash": out["runtime_error"]}
        out["trace"].append({"stage": "Sense", "Observation": obs})
        return obs
