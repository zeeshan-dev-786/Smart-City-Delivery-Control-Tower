"""Tests for the semester project (Tasks 1-4). Run: python -m pytest -q tests/test_project.py"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from config.settings import PROJECT_ROOT, stamp
from part_c.alpha_beta import alpha_beta_search
from part_c.evaluation import load_tuned_weights
from part_c.minimax import minimax_search
from project.api import CostModel, plan
from project.city import Parcel
from project.context import build_context
from project.settings import apply_overrides, load_project_settings
from task1_rival.games import sample_close_states
from task1_rival.window import make_window
from task2_csp.backtracking import solve_backtracking
from task2_csp.experiments import make_instance
from task2_csp.min_conflicts import solve_min_conflicts
from task2_csp.model import CSPInstance, verify
from task3_risk.experiments import learn_network
from task3_risk.inference import QUERIES, exact, rejection_sample
from task3_risk.risk import risk_model
from task4_tower.day import Day
from task4_tower.dispatcher import Dispatcher
from task4_tower.tools import ControlTower
from task4_tower.validator import validate


@pytest.fixture(scope="module")
def ctx():
    return build_context()


@pytest.fixture(scope="module")
def bn(ctx):
    return learn_network(ctx, 600)


# ----------------------------------------------------------------- instance and core API
def test_instance_regenerates_from_cms_ids():
    out = subprocess.run([sys.executable, "oel_instance.py", "--project", "486689", "486683", "486680"],
                         cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout
    saved = json.loads((PROJECT_ROOT / "config" / "project_instance.json").read_text())
    assert json.loads(out) == saved


def test_plan_and_cost_agree(ctx):
    model = CostModel(ctx.world)
    for stop in ctx.world.delivery_stops:
        r = plan(ctx.world.start, [stop], model)
        assert r.found and abs(r.cost - model.cost(ctx.world.start, stop)) < 1e-6


def test_closed_cells_are_never_entered(ctx):
    seg = ctx.segment(0)
    model = CostModel(ctx.world, closed=seg)
    r = plan(ctx.world.start, ctx.world.delivery_stops, model)
    assert r.found and not set(r.path) & set(seg)


def test_risk_aware_astar_is_still_optimal(ctx, bn):
    """Multipliers >= 1 keep the OEL heuristic admissible: A* finds the UCS optimum on risk costs."""
    model, _ = risk_model(ctx, bn[2], rain=True, rush=True, roadworks_corridors={1})
    assert min(model.multipliers.values()) >= 1.0
    for goal in ctx.customers[:6]:
        a, u = plan(ctx.world.start, [goal], model, "A*"), plan(ctx.world.start, [goal], model, "UCS")
        assert abs(a.cost - u.cost) < 1e-6


def test_overrides_are_checked():
    s = apply_overrides(load_project_settings(), ["fleet_size=3", "risk_lambda=1.0"])
    assert s.fleet_size == 3 and len(s.vehicle_capabilities) == 3 and s.risk_lambda == 1.0
    with pytest.raises(ValueError):
        apply_overrides(load_project_settings(), ["fleet_size=0"])
    with pytest.raises(ValueError):
        apply_overrides(load_project_settings(), ["unknown_key=1"])


# ----------------------------------------------------------------- Task 1
def test_window_game_stays_in_window_and_pruning_keeps_value(ctx):
    w = load_tuned_weights()
    for st in sample_close_states(ctx, 8, 3):
        view = make_window(ctx.world, st.agent_pos, st.rival_pos)
        for pos in (st.agent_pos, st.rival_pos):
            for act in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                if view.static_move_legal(pos, act):
                    assert view.inside((pos[0] + act[0], pos[1] + act[1]))
        _, v1, n1 = minimax_search(view, st, 4, w)
        _, v2, n2 = alpha_beta_search(view, st, 4, w)
        assert abs(v1 - v2) < 1e-9 and n2 <= n1


# ----------------------------------------------------------------- Task 2
def test_solvers_return_valid_schedules(ctx):
    inst = make_instance(ctx, ctx.settings.parcels_per_day, 11)
    for res in (solve_backtracking(inst), solve_min_conflicts(inst, seed=1)):
        assert res.status == "solved" and res.verified
        assert not any(verify(inst, res.assignment).values())


def test_verify_finds_every_kind_of_broken_rule(ctx):
    s = ctx.settings
    far = max(ctx.customers, key=lambda c: ctx.tm.trip([c])[0])
    parcels = [Parcel(i, far, (0, 0), "cold_chain") for i in range(s.vehicle_capacity + 1)]
    inst = CSPInstance(parcels, s, ctx.tm)
    bad = {p.pid: (2, 1) for p in parcels}  # van 3 cannot carry cold-chain, slot 1 outside window, too many
    farthest = sorted(ctx.customers, key=lambda c: -ctx.tm.trip([c])[0])[:3]
    extra = [Parcel(100 + i, c, (1, 1), "standard") for i, c in enumerate(farthest)]  # one trip, 3 far stops
    extra.append(Parcel(110, far, (1, 1), "standard"))
    bad.update({100: (0, 1), 101: (0, 1), 102: (0, 1), 110: (3, 1)})  # vans 1, 3, 4 all load in slot 1
    inst.parcels += extra
    inst.by_id = {p.pid: p for p in inst.parcels}
    v = verify(inst, bad)
    assert v["a"] and v["b"] and v["c"] and v["d"] and v["e"]


def test_unary_domains_respect_windows_and_abilities(ctx):
    inst = make_instance(ctx, 30, 5)
    caps = ctx.settings.vehicle_capabilities
    for p in inst.parcels:
        for van, slot in inst.domains[p.pid]:
            assert p.window[0] <= slot <= p.window[1] and p.kind in caps[van]


# ----------------------------------------------------------------- Task 3
def test_tables_are_distributions_and_network_is_valid(bn):
    _, cpts, model = bn
    for node in cpts.values():
        for row in node["rows"]:
            assert abs(sum(row["p"]) - 1.0) < 1e-9
    assert model.check_model() and len(model.nodes()) >= 6


def test_rejection_sampling_converges_and_explaining_away(bn):
    _, cpts, model = bn
    rng = np.random.default_rng(0)
    for q in QUERIES:
        est, acc = rejection_sample(cpts, q, 100_000, rng)
        assert acc > 0 and abs(est - exact(model, q)) < 0.03
    q3a, q3b = (exact(model, q) for q in QUERIES if q.name in ("Q3a", "Q3b"))
    assert q3b < q3a


# ----------------------------------------------------------------- Task 4
def test_one_day_runs_in_every_configuration(ctx, bn):
    for config in ("C0", "C1", "C2"):
        m = Day(ctx, bn[2], config, ctx.settings.seed + 9000).run(until_slot=4)
        assert 0 <= m["on_time"] <= m["delivered"] <= m["parcels"]
        assert m["total_cost"] > 0


def test_validator_rejects_values_that_do_not_exist(ctx):
    s, n = ctx.settings, len(ctx.customers)
    assert not validate("plan_route", {"stop_order": [30], "van": 1}, s, n).valid
    assert not validate("reschedule", {"reason": "vehicle_breakdown", "broken_van": 7}, s, n).valid
    assert not validate("query_risk", {"corridor": "north-east"}, s, n).valid
    assert not validate("simulate", {"slots": 4, "seed": 3}, s, n).valid
    assert validate("query_risk", {"corridor": "East", "rain": True}, s, n).clean["corridor"] == "east"


def test_dispatcher_without_validator_can_crash(ctx, bn):
    tower = ControlTower(ctx, bn[2])
    on = Dispatcher(tower, use_validation=True, backend="offline").dispatch("Deliver stop 30 first with van 1.")
    off = Dispatcher(tower, use_validation=False, backend="offline").dispatch("Deliver stop 30 first with van 1.")
    assert on["validation_errors"] and on["runtime_error"] is None
    assert off["runtime_error"] is not None


def test_stamp_on_saved_results():
    folder = PROJECT_ROOT / "experiments" / "results" / "project"
    files = list(folder.glob("*.json"))
    if not files:
        pytest.skip("run python run_all.py first")
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "replies" not in data:
            assert data.get("stamp") == stamp(), f.name
