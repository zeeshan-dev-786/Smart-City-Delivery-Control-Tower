"""Part E: the controller and the real Streamlit page, without the live LLM."""

from concurrent.futures import ThreadPoolExecutor
import inspect
import io
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from config.settings import stamp
from environment.world import ONE_WAY_TWIST, WIND_TWIST
from part_e import visualizer
from part_e.integration import AgentController
from part_e.visualizer import render_episode_figure

APP = str(Path(__file__).resolve().parent.parent / "part_e" / "app.py")


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "your_key")  # forces the offline parser; never calls the network


def test_request_in_mid_journey_starts_at_the_agent():
    """Regression: requests used to be planned from the depot."""
    ctrl = AgentController(use_llm=False)
    ctrl.plan_from_controls()
    while not ctrl.episode.delivered_order and ctrl.step() == "running":
        pass
    position, done = ctrl.episode.agent_pos, ctrl.episode.delivered_order[0]
    number = next(i for i, s in enumerate(ctrl.world.delivery_stops, 1) if s != done)
    out = ctrl.dispatch_nl(f"Plan a route to deliver stop {number} first using UCS and avoid ford.")
    assert out["success"] and out["route_call"]["result"]["path"][0] == position
    ctrl.select_planner("BFS", "twist_mst")  # the sidebar must not overwrite an active request
    assert ctrl.episode.algorithm == "UCS"
    assert ctrl.episode.constraints.avoid_terrains == ("ford",)
    ctrl.reset()
    assert ctrl.episode.constraints.avoid_terrains == ()


def test_map_can_be_drawn_from_many_threads():
    """Regression: overlapping redraws used to crash, because pyplot shares one list of figures."""
    ctrl = AgentController(use_llm=False)

    def draw(_):
        render_episode_figure(ctrl.episode).savefig(io.BytesIO(), dpi=40)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(draw, range(12)))
    assert "pyplot" not in inspect.getsource(visualizer).split('"""')[2]


def test_viva_changes():
    ctrl = AgentController(use_llm=False)
    ctrl.change_instance(1, (11, 18) if ctrl.world.is_traversable((11, 18)) else None,
                         {WIND_TWIST: False, ONE_WAY_TWIST: False}, "chaser")
    ctrl.update_parameters(0.5, 0.0, 1.0, 10, 5, 2)
    assert ctrl.world.slip_probability == 0.5 and ctrl.world.adversary_type == "chaser"
    assert ctrl.plan_from_controls().found


@pytest.mark.parametrize("algorithm", ["A*", "UCS", "BFS", "Greedy", "IDS", "DLS"])
def test_page_runs_every_algorithm(algorithm):
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception and any(stamp() in c.value for c in app.caption)
    app.selectbox[0].set_value(algorithm).run()
    next(b for b in app.button if "Full" in b.label).click().run()
    assert not app.exception
    ctrl = app.session_state["ctrl"]
    assert ctrl.episode.status in ("all_delivered", "intercepted", "out_of_time")
