"""Part D: LLM dispatcher agent (LangChain + Gemini) with a Thought / Action / Observation loop.

Loop: the LLM reads the request, picks a tool, the validator checks the arguments, the tool runs,
and the observation goes back to the LLM, which either calls another tool or answers the user.
Mapping to the agent loop: request and Observation = Sense, Thought = Reason, Action = Act.

Without an API key (or if the service fails) a small rule-based parser is used instead. The
``backend`` field always says which one answered, so the two are never mixed up in results.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from config.settings import PROJECT_ROOT
from environment.world import GridWorld
from part_d.toolkit import DispatcherToolkit
from part_d.validator import validate_tool_call

DEFAULT_MODEL = "gemini-3.5-flash-lite"
OFFLINE_BACKEND = "offline rule-based parser"
MAX_ROUNDS = 5  # LLM turns per request
HIDDEN_FROM_TRACE = ("all_actions", "path")

SYSTEM_PROMPT = """You are the dispatcher of an autonomous delivery agent in a grid city.
You never compute routes yourself; you call tools.

City facts: stops are numbered 1 to {n_stops}. Terrains and cost per cell: {terrains}.
Algorithms: A*, UCS, BFS, DLS, IDS, Greedy. A* is the default when the user names none.

Rules:
1. Write your reasoning in the "thought" argument of every tool call.
2. Copy every constraint of the user into the arguments (stop order, terrains to avoid, cost
   limit, algorithm, number of steps). Never add a constraint the user did not ask for.
3. Pass names and numbers exactly as the user wrote them, even if they look wrong. A validator
   checks them. Never silently replace a wrong value with another one.
4. If a tool call is rejected because of something the user asked for, do not call the tool again
   with a different value. Explain the problem and ask the user.
5. If the user asks for several things, call the tools one after the other, in that order.
6. When everything is done, answer in one or two sentences using the observations. Say clearly if
   no route was found or a limit was exceeded."""


class LLMUnavailable(RuntimeError):
    """The LLM service could not answer (no key, quota used up, network problem)."""


class GeminiClient:
    """Thin wrapper around LangChain's Gemini chat model: rate limiting and patient retries."""

    def __init__(self, tools: list[Any], max_attempts: int = 1) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key or key.startswith("your_"):
            raise LLMUnavailable("no API key configured")
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.max_attempts = max_attempts
        self.min_interval = 60.0 / float(os.getenv("GEMINI_REQUESTS_PER_MINUTE", "12"))
        self._last_call = 0.0
        self._llm = ChatGoogleGenerativeAI(
            model=self.model_name, temperature=0, google_api_key=key, timeout=40, max_retries=0
        ).bind_tools(tools)

    def invoke(self, messages: list[Any]) -> AIMessage:
        for attempt in range(1, self.max_attempts + 1):
            if self.max_attempts > 1:  # batch experiments stay under the free-tier rate limit
                time.sleep(max(0.0, self._last_call + self.min_interval - time.monotonic()))
            self._last_call = time.monotonic()
            try:
                return self._llm.invoke(messages)
            except Exception as exc:
                if attempt == self.max_attempts:
                    raise LLMUnavailable(type(exc).__name__) from exc
                time.sleep(20.0 * attempt)
        raise LLMUnavailable("no attempts left")


def parse_offline(request: str) -> tuple[str, dict[str, Any], str]:
    """Rule-based fallback. It copies what the user wrote; checking is the validator's job."""
    low = request.lower()
    route_words = any(word in low for word in ("plan", "deliver", "route"))

    if re.search(r"\bsimulat|\brollout", low) and not route_words:
        found = re.search(r"(\d+)\s*(?:time\s*)?steps?", low)
        return "simulate", {"steps": int(found.group(1)) if found else 5}, "The request asks for a simulation."
    if not route_words and re.search(r"road block|closure|one-way|one way|wind", low):
        found = re.search(r"(?:time|t\s*=)\s*(\d+)", low)
        return "inspect_road_blocks", {"at_time": int(found.group(1)) if found else 0}, "The request asks about road status."

    args: dict[str, Any] = {}
    algorithm = re.search(r"\b(?:using|use|with)\s+(a\*|astar|[a-z]+_[a-z_]+|bfs|ucs|dls|ids|greedy)", low)
    if algorithm:
        args["algorithm"] = algorithm.group(1)
    stops = [int(x) for x in re.findall(r"stop\s*0*(\d+)", low)]
    if stops:
        args["stop_order"] = stops
    # "avoid X" is copied as written; after the vaguer words "no" and "off" only terrains count.
    avoid = re.findall(r"\bavoid(?:ing)?\s+([a-z]+)", low)
    avoid += re.findall(r"\b(?:no|off|and)\s+(road|grass|mud|ford)\b", low)
    if avoid:
        args["avoid_terrains"] = avoid
    cost = re.search(r"(?:under|below|less than|at most|no more than|budget of)\s*(\d+(?:\.\d+)?)", low)
    if cost:
        args["max_cost"] = float(cost.group(1))
    return "plan_route", args, "The request asks for a route; constraints were copied from the text."


class LLMDispatcher:
    """Connects natural-language requests to the validated tools."""

    def __init__(
        self,
        world: GridWorld,
        use_validation: bool = True,
        client: Any | None = None,
        use_llm: bool = True,
        allow_fallback: bool = True,
    ) -> None:
        self.world = world
        self.use_validation = use_validation
        self.allow_fallback = allow_fallback
        self.toolkit = DispatcherToolkit(world)
        self.client = client
        self.unavailable_reason = "" if use_llm else "LLM switched off"
        if client is None and use_llm:
            try:
                self.client = GeminiClient(self.toolkit.langchain_tools())
            except LLMUnavailable as exc:
                self.unavailable_reason = str(exc)
        self.backend = f"LLM: {self.client.model_name}" if self.client else OFFLINE_BACKEND

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            n_stops=len(self.world.delivery_stops),
            terrains=", ".join(f"{name} = {cost}" for name, cost in self.world.instance["terrain_cost"].items()),
        )

    def dispatch(self, request: str) -> dict[str, Any]:
        """Handle one request and return the full trace, the tool calls and the outcome."""
        self.toolkit.begin_request()
        out: dict[str, Any] = {
            "request": request,
            "backend": self.backend,
            "trace": [{"stage": "Sense", "Request": request}],
            "calls": [],
            "validation_errors": [],
            "runtime_error": None,
            "final_answer": "",
        }
        if self.client is not None:
            try:
                self._run_llm_loop(request, out)
                return self._finish(out)
            except LLMUnavailable as exc:
                if not self.allow_fallback:
                    raise
                out["backend"] = f"{OFFLINE_BACKEND} (LLM unavailable: {exc})"
                out["trace"] = out["trace"][:1]
                out["calls"], out["validation_errors"], out["runtime_error"] = [], [], None
        tool_name, args, thought = parse_offline(request)
        self._act(tool_name, args, thought, out)
        return self._finish(out)

    def _run_llm_loop(self, request: str, out: dict[str, Any]) -> None:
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
                observation = self._act(call["name"], args, thought, out)
                messages.append(ToolMessage(json.dumps(observation, default=str), tool_call_id=call["id"]))
                if out["runtime_error"]:
                    return  # without validation a bad argument crashes the tool

    def _act(self, tool_name: str, args: dict[str, Any], thought: str, out: dict[str, Any]) -> dict[str, Any]:
        """Validate and execute one tool call, and write Thought / Action / Observation to the trace."""
        call: dict[str, Any] = {"tool": tool_name, "args": dict(args), "status": "executed", "result": None}
        shown = ", ".join(f"{k}={v!r}" for k, v in args.items() if v is not None)
        out["trace"].append({"stage": "Reason", "Thought": thought or "(none given)"})
        out["trace"].append({"stage": "Act", "Action": f"{tool_name}({shown})"})
        out["calls"].append(call)

        if self.use_validation:
            check = validate_tool_call(tool_name, args, self.world, self.toolkit.mission.delivered)
            if not check.valid:
                call["status"] = "rejected"
                out["validation_errors"] += check.errors
                observation = {"rejected_by_validator": check.errors}
                out["trace"].append({"stage": "Sense", "Observation": observation})
                return observation
            args = call["args"] = check.sanitized_args
        try:
            call["result"] = self.toolkit.execute(tool_name, args)
            observation = {k: v for k, v in call["result"].items() if k not in HIDDEN_FROM_TRACE}
        except Exception as exc:
            call["status"] = "crashed"
            out["runtime_error"] = f"{type(exc).__name__}: {exc}"
            observation = {"crash": out["runtime_error"]}
        out["trace"].append({"stage": "Sense", "Observation": observation})
        return observation

    @staticmethod
    def _finish(out: dict[str, Any]) -> dict[str, Any]:
        """Add a short summary: the last executed call, its result, and whether it succeeded."""
        executed = [c for c in out["calls"] if c["status"] == "executed"]
        routes = [c for c in executed if c["tool"] == "plan_route"]
        out["tool_calls"] = len(out["calls"])
        out["rejected_by_validator"] = bool(out["validation_errors"]) and not executed
        out["route_call"] = routes[-1] if routes else None
        out["result"] = executed[-1]["result"] if executed else None
        out["success"] = bool(executed) and out["runtime_error"] is None and all(
            c["result"]["found"] and c["result"]["within_budget"] for c in routes
        )
        return out
