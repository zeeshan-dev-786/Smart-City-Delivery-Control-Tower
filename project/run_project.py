"""Run the semester-project experiments and print a short, stamped summary of every task."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from typing import Any

from config.settings import stamp
from project.context import build_context
from project.settings import save_result


def _line(text: str = "") -> None:
    print(text, flush=True)


def run_project(tasks: list[int], quick: bool = False, overrides: list[str] | None = None,
                llm_backend: str = "replay") -> dict[str, Any]:
    t0 = time.time()
    _line(stamp())
    ctx = build_context(overrides=overrides)
    s = ctx.settings
    _line(f"Instance 0c94ebfd | fleet {s.fleet_size} x capacity {s.vehicle_capacity} | {s.parcels_per_day} parcels/day "
          f"(stress {s.stress_test_parcels}) | {s.horizon_slots} slots | bays {s.charging_bays} | lambda {s.risk_lambda} "
          f"| slip {s.slip_probability} | rival {s.adversary} depth {s.adversary_search_depth}")
    if overrides:
        _line(f"Overrides: {overrides}")
    cal = ctx.calibration
    _line(f"Time model: slot {s.slot_length} | slip factor {cal['slip_factor']} (rain {cal['slip_factor_rain']}) | "
          f"wind reserve {cal['wind_reserve']} (rain {cal['wind_reserve_rain']})")
    save_result("context.json", ctx.summary(), s)
    done: dict[str, Any] = {}

    if 1 in tasks:
        from task1_rival.games import run_task1
        _line("\n== Task 1: rival agent (7x7 window game)")
        r = run_task1(ctx, quick)
        for row in r["depth_comparison"]:
            _line(f"  depth {row['depth']}: Minimax {row['minimax_nodes']['mean']:.1f} | Alpha-Beta "
                  f"{row['alpha_beta_ordered_nodes']['mean']:.1f} nodes ({row['saved_ordered_pct']}% saved)")
        g = r["games"]
        _line(f"  {g['n_games']} games: {g['wins']} W [{g['win_ci_95'][0]:.2f}, {g['win_ci_95'][1]:.2f}] / {g['draws']} D / "
              f"{g['losses']} L [{g['loss_ci_95'][0]:.2f}, {g['loss_ci_95'][1]:.2f}] | replans/game {g['replans_per_game']['mean']:.1f}")
        done["task1"] = True

    if 2 in tasks:
        from task2_csp.experiments import run_task2
        _line("\n== Task 2: fleet scheduling (CSP)")
        r = run_task2(ctx, quick)
        for label in ("daily", "stress"):
            for m, st in r[label]["methods"].items():
                _line(f"  {label:6s} {m:14s} solved {st['solved']}/{st['n']} | assignments {st['assignments_tried']['mean']:.0f} "
                      f"| {st['runtime_ms']['mean']:.1f} ms")
        done["task2"] = True

    bn = None
    if 3 in tasks or 4 in tasks:
        from task3_risk.experiments import learn_network
        _, _, bn = learn_network(ctx, 600 if quick else 3000)
    if 3 in tasks:
        from task3_risk.experiments import run_task3
        _line("\n== Task 3: delivery risk (Bayesian network)")
        r = run_task3(ctx, quick)
        for q in r["queries"]:
            smp = q["sampling"]
            _line(f"  {q['name']:4s} exact {q['exact']:.4f} | sampling 1k err {smp['1000']['abs_error']['mean']:.4f} "
                  f"| 100k err {smp['100000']['abs_error']['mean']:.4f}")
        ea = r["explaining_away"]
        _line(f"  explaining away: {ea['P(Roadworks|Congestion=high)']:.3f} -> {ea['P(Roadworks|Congestion=high,RushHour=yes)']:.3f}")
        done["task3"] = True

    if 4 in tasks:
        from task4_tower.comparison import run_comparison
        from task4_tower.llm_experiments import run_dispatcher_experiment
        _line("\n== Task 4: control tower")
        r = run_comparison(ctx, bn, quick=quick)
        for c, st in r["summary"].items():
            _line(f"  {c}: on-time {st['on_time_rate']['mean']:.3f} +- {st['on_time_rate']['margin']:.3f} | cost "
                  f"{st['total_cost']['mean']:.0f} +- {st['total_cost']['margin']:.0f} | interceptions "
                  f"{st['interceptions']['mean']:.1f} +- {st['interceptions']['margin']:.1f}")
        d = run_dispatcher_experiment(ctx, bn, backend=llm_backend)
        for mode in ("validator_off", "validator_on"):
            o = d[mode]
            _line(f"  dispatcher {mode}: {o['correct']}/10 correct, {o['crashes']} crashes, "
                  f"{o['caught_by_validator']} caught ({o['backend']})")
        done["task4"] = True

    meta = {"tasks": tasks, "quick": quick, "overrides": overrides or [], "llm_backend": llm_backend,
            "settings_fingerprint": hashlib.sha256(json.dumps(s.to_dict(), sort_keys=True).encode()).hexdigest()[:16],
            "runtime_s": round(time.time() - t0, 1), "python": platform.python_version(), "platform": platform.platform()}
    save_result("run_metadata.json", meta, s)
    _line(f"\nDone in {meta['runtime_s']} s. Results: experiments/results/project/, figures: reports/project/")
    _line(stamp())
    return done
