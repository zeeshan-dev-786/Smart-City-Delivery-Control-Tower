"""Task 3 experiments: simulate, count tables, build the network, query it, sample it, route with it."""

from __future__ import annotations

import csv
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from experiments.stats import mean_ci_95
from project.context import Context
from project.figures import draw_city, save
from project.settings import PROJECT_RESULTS_DIR, save_result
from task3_risk.inference import QUERIES, exact, rejection_sample
from task3_risk.network import EDGES, NODES, build_pgmpy, count_cpts
from task3_risk.risk import evaluate_route_change, find_route_change
from task3_risk.simulator import BASE_RATES, CONGESTION_THRESHOLD, DELAY_THRESHOLD, simulate_records

_BN_CACHE: dict[str, Any] = {}


def learn_network(ctx: Context, n_runs: int = 3000):
    """Simulate, count and build (cached per settings, so the day loop can reuse it)."""
    key = f"{repr(ctx.settings.to_dict())}|{n_runs}"
    if key not in _BN_CACHE:
        records = simulate_records(ctx, n_runs, ctx.settings.seed + 3000)
        cpts = count_cpts(records)
        _BN_CACHE[key] = (records, cpts, build_pgmpy(cpts))
    return _BN_CACHE[key]


def run_task3(ctx: Context, quick: bool = False) -> dict[str, Any]:
    n_runs = 600 if quick else 3000
    records, cpts, bn = learn_network(ctx, n_runs)
    _write_records(records)

    queries = []
    rng = np.random.default_rng(ctx.settings.seed + 3100)
    repeats = 5 if quick else 30
    for q in QUERIES:
        ex = exact(bn, q)
        row = {"name": q.name, "target": q.target, "value": q.value, "evidence": q.evidence,
               "meaning": q.meaning, "exact": round(ex, 6), "sampling": {}}
        for n in (1000, 100_000):
            ests, accepted = [], []
            for _ in range(repeats):
                est, acc = rejection_sample(cpts, q, n, rng)
                if est is not None:
                    ests.append(est)
                    accepted.append(acc)
            errs = [abs(e - ex) for e in ests]
            row["sampling"][str(n)] = {
                "repeats": repeats, "first_estimate": round(ests[0], 6) if ests else None,
                "mean_estimate": mean_ci_95(ests), "abs_error": mean_ci_95(errs),
                "accepted_samples": mean_ci_95(accepted), "acceptance_rate": round(float(np.mean(accepted)) / n, 4) if accepted else 0,
            }
        queries.append(row)
    q3a = next(r for r in queries if r["name"] == "Q3a")["exact"]
    q3b = next(r for r in queries if r["name"] == "Q3b")["exact"]

    example = find_route_change(ctx, bn)
    evaluation = evaluate_route_change(ctx, bn, example, 30 if quick else 200, ctx.settings.seed + 3200) if example else None

    out = {
        "n_simulator_runs": n_runs,
        "assumed_base_rates": BASE_RATES,
        "rush_hour_slots": list(ctx.settings.rush_hour_slots),
        "delay_definition": f"leg cost > {DELAY_THRESHOLD} x slip_factor x planned cost (or not reached)",
        "congestion_definition": f">= {CONGESTION_THRESHOLD} closures on the route during the leg",
        "nodes": list(NODES), "edges": EDGES, "cpts": cpts,
        "marginals_in_records": {k: round(float(np.mean([r[k] for r in records])), 4)
                                  for k in ("rain", "rush", "roadworks", "sensor_outage", "congestion", "delay")},
        "queries": queries,
        "explaining_away": {"P(Roadworks|Congestion=high)": q3a, "P(Roadworks|Congestion=high,RushHour=yes)": q3b,
                            "drop": round(q3a - q3b, 6), "observed": q3b < q3a},
        "risk_lambda": ctx.settings.risk_lambda,
        "route_change_example": example,
        "route_change_evaluation": evaluation,
    }
    save_result("task3_risk.json", out, ctx.settings)
    _plots(ctx, out)
    return out


def _write_records(records: list[dict]) -> None:
    PROJECT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    from config.settings import stamp
    with open(PROJECT_RESULTS_DIR / "task3_simulator_records.csv", "w", newline="", encoding="utf-8") as f:
        f.write(f"# {stamp()}\n")
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)


POS = {"Weather": (0.12, 0.82), "RushHour": (0.42, 0.82), "Roadworks": (0.72, 0.82),
       "Congestion": (0.42, 0.48), "SensorOutage": (0.82, 0.48), "Delay": (0.56, 0.14)}


def _plots(ctx: Context, out: dict[str, Any]) -> None:
    # 1. the network
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for a, b in EDGES:
        (x0, y0), (x1, y1) = POS[a], POS[b]
        ax.annotate("", xy=(x1, y1 + 0.06), xytext=(x0, y0 - 0.06),
                    arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.6, shrinkA=8, shrinkB=8))
    for n, (x, y) in POS.items():
        color = "#0f6e70" if n in ("Congestion", "Delay") else "#e8590c"
        ax.text(x, y, n, ha="center", va="center", fontsize=11, color="white",
                bbox=dict(boxstyle="round,pad=0.5", fc=color, ec="none"))
    ax.text(0.02, 0.02, "orange = causes drawn in the simulator, teal = measured outcomes", fontsize=8, transform=ax.transAxes)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(f"Task 3: Bayesian network (tables counted from {out['n_simulator_runs']} simulator runs)")
    save(fig, "task3_network.png")

    # 2. sampling vs exact
    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = [q["name"] for q in out["queries"]]
    x = np.arange(len(names))
    for j, (n, c) in enumerate((("1000", "#e8590c"), ("100000", "#0f6e70"))):
        m = [q["sampling"][n]["abs_error"]["mean"] or 0 for q in out["queries"]]
        e = [q["sampling"][n]["abs_error"]["margin"] or 0 for q in out["queries"]]
        ax.bar(x + (j - 0.5) * 0.38, m, 0.38, yerr=e, capsize=3, color=c, label=f"{int(n):,} samples")
    ax.set_xticks(x, names)
    ax.set_ylabel("|sampled - exact|")
    ax.set_title("Task 3: rejection sampling error vs exact inference (mean of repeats, 95% CI)")
    ax.legend()
    save(fig, "task3_sampling_error.png")

    # 3. route change
    ex = out.get("route_change_example")
    if ex:
        fig, ax = plt.subplots(figsize=(6.2, 6.4))
        k = ex["corridor_index"]
        shade = {cell: 1.0 for cell, kk in ctx.corridor_of_cell.items() if kk == k}
        draw_city(ax, ctx.world, shade=shade)
        for path, color, label in ((ex["plain_route"], "#1c1c1c", "plain cost"), (ex["risk_route"], "#e8590c", "risk-aware cost")):
            ys, xs = zip(*path)
            ax.plot(xs, ys, "-", color=color, lw=3 if color == "#e8590c" else 2, label=label, alpha=0.9)
        gy, gx = ex["goal"]
        ax.scatter([gx], [gy], s=120, c="#0f6e70", zorder=6)
        ax.legend(loc="lower left", fontsize=8)
        ax.set_title(f"Task 3: roadworks announced in the {ex['corridor']} corridor (red) move the route", fontsize=9)
        save(fig, "task3_route_change.png")
