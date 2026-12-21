"""Task 2 experiments: every solver on the daily and the stress instances, with 95% CIs."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from experiments.stats import mean_ci_95, wilson_ci_95
from project.city import generate_parcels
from project.context import Context
from project.figures import save
from project.settings import save_result
from task2_csp.backtracking import solve_backtracking
from task2_csp.min_conflicts import solve_min_conflicts
from task2_csp.model import RULES, CSPInstance, verify

METHODS = ("BT", "BT+FC", "BT+MRV+FC", "Min-conflicts")


def make_instance(ctx: Context, n: int, seed: int) -> CSPInstance:
    parcels, _hidden = generate_parcels(ctx.settings, ctx.customers, ctx.tm, n, seed)
    return CSPInstance(parcels, ctx.settings, ctx.tm)


def run_method(inst: CSPInstance, method: str, seed: int, time_limit: float):
    if method == "Min-conflicts":
        return solve_min_conflicts(inst, seed=seed, time_limit_s=time_limit)
    fc, mrv = {"BT": (False, False), "BT+FC": (True, False), "BT+MRV+FC": (True, True)}[method]
    return solve_backtracking(inst, use_fc=fc, use_mrv=mrv, time_limit_s=time_limit)


def summarize(runs: list) -> dict[str, Any]:
    solved = [r for r in runs if r.status == "solved"]
    return {
        "n": len(runs),
        "solved": len(solved),
        "solved_ci_95": wilson_ci_95(len(solved), len(runs)),
        "timeouts": sum(r.status == "timeout" for r in runs),
        "verified": sum(r.verified for r in runs),
        "assignments_tried": mean_ci_95([r.assignments_tried for r in runs]),
        "assignments_tried_solved_only": mean_ci_95([r.assignments_tried for r in solved]),
        "backtracks": mean_ci_95([r.backtracks for r in runs]),
        "runtime_ms": mean_ci_95([r.runtime_ms for r in runs]),
        "runtime_ms_solved_only": mean_ci_95([r.runtime_ms for r in solved]),
    }


def run_task2(ctx: Context, quick: bool = False) -> dict[str, Any]:
    s = ctx.settings
    n_inst = 3 if quick else 15
    limit = 1.0 if quick else 3.0
    seeds = [s.seed + 2000 + i for i in range(n_inst)]
    out: dict[str, Any] = {"rules": RULES, "time_limit_s": limit, "n_instances": n_inst,
                           "slot_length": s.slot_length, "calibration": ctx.calibration}
    example_trace = None
    for label, n in (("daily", s.parcels_per_day), ("stress", s.stress_test_parcels)):
        try:
            insts = [make_instance(ctx, n, sd) for sd in seeds]
        except RuntimeError as exc:  # e.g. after a viva change: more parcels than trips can carry
            cap = s.horizon_slots * s.charging_bays * s.vehicle_capacity
            out[label] = {"parcels": n, "infeasible": str(exc), "upper_bound_parcels_per_day": cap, "methods": {}}
            print(f"  {label}: {n} parcels cannot fit in one day with these settings "
                  f"(at most {cap} = slots x bays x capacity, fewer with travel times). Skipped.")
            continue
        block: dict[str, Any] = {
            "parcels": n,
            "domain_size_mean": float(np.mean([np.mean([len(d) for d in i.domains.values()]) for i in insts])),
            "unary_domain_reduction": float(np.mean([i.domain_reduction() for i in insts])),
            "methods": {},
        }
        for m in METHODS:
            runs = [run_method(i, m, sd, limit) for i, sd in zip(insts, seeds)]
            for i, r in zip(insts, runs):  # an independent check of every reported solution
                if r.status == "solved":
                    assert not any(verify(i, r.assignment).values()), f"{m} returned an invalid schedule"
            block["methods"][m] = summarize(runs)
            if label == "stress" and m == "Min-conflicts":
                example_trace = getattr(runs[0], "trace", None)
        out[label] = block

    # Scaling: how the two good methods behave as the day fills up
    sizes = [48, 70, 100] if quick else [48, 70, 85, 100, 115]
    cap = s.horizon_slots * s.charging_bays * s.vehicle_capacity
    sizes = [n for n in sizes if n <= cap] or [min(sizes)]
    scale_seeds = seeds[: (2 if quick else 6)]
    scaling = []
    for n in sizes:
        try:
            insts = [make_instance(ctx, n, sd) for sd in scale_seeds]
        except RuntimeError:
            continue
        row = {"parcels": n}
        for m in ("BT+MRV+FC", "Min-conflicts"):
            row[m] = summarize([run_method(i, m, sd, limit) for i, sd in zip(insts, scale_seeds)])
        scaling.append(row)
    out["scaling"] = scaling
    out["min_conflicts_trace_stress"] = example_trace

    # Example schedule of the first daily instance, for the report and the dashboard
    inst = make_instance(ctx, s.parcels_per_day, seeds[0])
    sol = run_method(inst, "BT+MRV+FC", seeds[0], limit)
    out["example_daily_schedule"] = {
        "parcels": [p.to_dict() for p in inst.parcels],
        "assignment": {str(k): v for k, v in sol.assignment.items()},
        "violations": {k: len(v) for k, v in verify(inst, sol.assignment).items()} if sol.assignment else None,
    }
    save_result("task2_csp.json", out, s)
    if out["daily"]["methods"] and out["stress"]["methods"] and out["scaling"]:
        _plots(out)
    return out


def _plots(out: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.38
    x = np.arange(len(METHODS))
    for ax, key, title in ((axes[0], "assignments_tried", "Assignments tried (log scale)"),
                           (axes[1], "runtime_ms", "Run time in ms (log scale)")):
        for j, label in enumerate(("daily", "stress")):
            stats = [out[label]["methods"][m][key] for m in METHODS]
            means = [max(st["mean"], 0.5) for st in stats]
            err = [st["margin"] for st in stats]
            ax.bar(x + (j - 0.5) * width, means, width, yerr=err, capsize=3,
                   label=f"{label} ({out[label]['parcels']} parcels)", color=["#0f6e70", "#e8590c"][j])
        ax.set_yscale("log")
        ax.set_xticks(x, METHODS)
        ax.set_title(title)
        ax.legend(fontsize=8)
    for j, label in enumerate(("daily", "stress")):
        for i, m in enumerate(METHODS):
            st = out[label]["methods"][m]
            axes[0].text(i + (j - 0.5) * width, 0.6, f"{st['solved']}/{st['n']}", ha="center", fontsize=7, color="white")
    fig.suptitle("Task 2: solvers on the daily and stress instances (mean, 95% CI; x/n = solved)")
    save(fig, "task2_solvers.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sizes = [r["parcels"] for r in out["scaling"]]
    for m, c in (("BT+MRV+FC", "#0f6e70"), ("Min-conflicts", "#7048e8")):
        axes[0].plot(sizes, [r[m]["runtime_ms"]["mean"] for r in out["scaling"]], "o-", color=c, label=m)
        axes[1].plot(sizes, [r[m]["solved"] / r[m]["n"] for r in out["scaling"]], "o-", color=c, label=m)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("parcels per day")
    axes[0].set_ylabel("run time (ms)")
    axes[1].set_xlabel("parcels per day")
    axes[1].set_ylabel("share solved")
    axes[1].set_ylim(-0.05, 1.05)
    axes[0].legend()
    trace = out.get("min_conflicts_trace_stress")
    fig.suptitle("Task 2: scaling with the number of parcels")
    save(fig, "task2_scaling.png")
    if trace:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.plot(trace, color="#7048e8")
        ax.set_xlabel("min-conflicts step")
        ax.set_ylabel("broken rules")
        ax.set_title("Task 2: min-conflicts on a 100-parcel stress day")
        save(fig, "task2_min_conflicts_trace.png")
