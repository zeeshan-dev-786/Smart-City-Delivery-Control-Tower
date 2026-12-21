"""Part D: validator, tools and the Thought/Action/Observation loop (no network needed)."""

import pytest
from langchain_core.messages import AIMessage

from environment.world import GridWorld
from part_d.dispatcher import LLMDispatcher
from part_d.llm_experiments import REQUESTS, judge, judge_rejected_attempts
from part_d.toolkit import DispatcherToolkit
from part_d.validator import validate_tool_call


class ScriptedClient:
    """Stands in for the LLM: returns prepared replies."""

    model_name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)

    def invoke(self, messages):
        return self.replies.pop(0)


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "1", "type": "tool_call"}])


@pytest.fixture
def world():
    return GridWorld.from_config()


@pytest.mark.parametrize(
    "tool, args",
    [
        ("plan_route", {"stop_order": [9]}),
        ("plan_route", {"stop_order": [1, 1]}),
        ("plan_route", {"stop_order": [True]}),
        ("plan_route", {"algorithm": "fast_astar"}),
        ("plan_route", {"avoid_terrains": ["lava"]}),
        ("plan_route", {"max_cost": -5}),
        ("plan_route", {"speed": 3}),
        ("simulate", {"steps": 0}),
        ("inspect_road_blocks", {"at_time": -1}),
        ("fly", {}),
    ],
)
def test_validator_rejects_bad_calls(world, tool, args):
    assert not validate_tool_call(tool, args, world).valid


def test_validation_turns_a_crash_into_a_rejection(world):
    for use_validation in (False, True):
        client = ScriptedClient(call("plan_route", stop_order=[9]), AIMessage(content="Stop 9 does not exist."))
        out = LLMDispatcher(world, use_validation, client=client).dispatch("stop 9 first")
        assert bool(out["runtime_error"]) is not use_validation
        assert out["rejected_by_validator"] is use_validation


def test_trace_contains_thought_action_observation(world):
    client = ScriptedClient(call("plan_route", thought="A* is cheapest.", stop_order=[3]), AIMessage(content="Done."))
    out = LLMDispatcher(world, client=client).dispatch("stop 3 first")
    assert [t["stage"] for t in out["trace"]] == ["Sense", "Reason", "Act", "Sense", "Reason"]
    assert out["trace"][1]["Thought"] == "A* is cheapest." and out["success"]
    assert out["trace"][3]["Observation"]["delivery_order"][0] == 3


def test_simulate_tool_is_stochastic(world):
    """Regression: the tool used to report zero slips and drifts every time."""
    result = DispatcherToolkit(world).simulate(steps=60)
    assert result["slips"] > 0 and result["wind_drifts"] > 0


def test_judge_records_invented_arguments():
    run = {"calls": [{"tool": "plan_route", "args": {"stop_order": [3], "max_cost": 10}, "status": "executed"}]}
    assert any("invented argument" in m for m in judge(REQUESTS[0], run))


def test_offline_parser_is_labelled(world):
    out = LLMDispatcher(world, use_llm=False).dispatch("Plan a route with UCS and avoid ford.")
    assert "offline" in out["backend"] and out["route_call"]["args"]["algorithm"] == "UCS"


@pytest.mark.parametrize("limits", [{"max_cost": 120}, {"avoid_terrains": ["mud"]}])
def test_simulate_refuses_a_route_that_breaks_the_limits(world, limits):
    tools = DispatcherToolkit(world)
    tools.plan_route(**limits)
    result = tools.simulate(steps=5)
    assert result["steps_simulated"] == 0 and "refused" in result
    tools.begin_request()  # the next request may simulate the normal route again
    assert tools.simulate(steps=5)["steps_simulated"] == 5


def test_judge_needs_proof_that_an_impossible_request_was_stopped():
    request = REQUESTS[13]  # stop 9 does not exist
    rejected = {"tool": "plan_route", "args": {"stop_order": [9], "algorithm": "A*"}, "status": "rejected"}
    dropped = {**rejected, "args": {"algorithm": "A*"}, "status": "executed"}
    assert judge(request, {"calls": [rejected]}) == []
    assert judge(request, {"calls": []}) and judge(request, {"calls": [dropped]})


def test_judge_notices_a_forgotten_last_stop():
    calls = [{"tool": "plan_route", "args": {"stop_order": [4, 5, 2], "avoid_terrains": ["ford"]}, "status": "executed"},
             {"tool": "simulate", "args": {"steps": 20}, "status": "executed"}]
    assert any("stop_order" in m for m in judge(REQUESTS[19], {"calls": calls}))


def test_mistakes_in_rejected_calls_are_recorded():
    call = {"tool": "plan_route", "args": {"stop_order": [4, 5, 2], "avoid_terrains": ["water"]}, "status": "rejected"}
    assert len(judge_rejected_attempts(REQUESTS[19], {"calls": [call]})) == 2
