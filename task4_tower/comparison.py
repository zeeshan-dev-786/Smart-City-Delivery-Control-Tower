"""Task 4: C0 vs C1 vs C2 over the same simulated days (mean and 95% CI, plus paired differences)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from config.settings import stamp
from experiments.stats import mean_ci_95
from project.context import Context
from project.figures import save
from project.settings import PROJECT_RESULTS_DIR, save_result
from task4_tower.day import CONFIGS, Day

MEASURES = ("on_time_rate", "total_cost", "interceptions", "missed", "mean_lateness")


def run_comparison(ctx: Context, bn, n_days: int = 15, quick: bool = False) -> dict[str, Any]:
    n_days = 2 if quick else n_days
    seeds = [ctx.settings.seed + 9000 + i for i in range(n_days)]
    days: dict[str, list[dict]] = {c: [] for c in CONFIGS}
    for sd in seeds:
        for c in CONFIGS:
            m = Day(ctx, bn, c, sd).run()
            days[c].append({k: v for k, v in m.items() if k != "events"})
            _write_log(c, sd, m)
    summary = {c: {k: mean_ci_95([d[k] for d in days[c]]) for k in MEASURES} for c in CONFIGS}
    paired = {}
    for a, b in (("C1", "C0"), ("C2", "C1"), ("C2", "C0")):
        paired[f"{a}-{b}"] = {k: mean_ci_95([x[k] - y[k] for x, y in zip(days[a], days[b])]) for k in MEASURES}
    out = {
        "n_days": n_days, "day_seeds": seeds, "summary": summary, "paired_differences": paired,
        "days": days,
        "rainy_days": sum(d["rain"] for d in days["C0"]),
        "days_with_roadworks": sum(bool(d["roadworks_corridors"]) for d in days["C0"]),
        "schedules_solved_by": _schedule_methods(days),
    }
    save_result("task4_comparison.json", out, ctx.settings)
    _plot(out)
    return out


def _schedule_methods(days: dict[str, list[dict]]) -> dict[str, dict[str, int]]:
    out = {}
    for c in ("C1", "C2"):
        counts: dict[str, int] = {}
        for d in days[c]:
            for s in d["schedules"]:
                key = f"{s['reason']}: {s['method']} {s['status']}"
                counts[key] = counts.get(key, 0) + 1
        out[c] = counts
    return out


def _write_log(config: str, seed: int, metrics: dict) -> None:
    folder = PROJECT_RESULTS_DIR / "task4_day_logs"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{config}_day_{seed}.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"stamp": stamp(), "config": config, "seed": seed}) + "\n")
        for e in metrics["events"]:
            f.write(json.dumps(e, default=str) + "\n")
        f.write(json.dumps({"summary": {k: metrics[k] for k in MEASURES}}) + "\n")


def _plot(out: dict[str, Any]) -> None:
    labels = {"on_time_rate": "on-time rate", "total_cost": "total route cost",
              "interceptions": "rival interceptions", "missed": "parcels not delivered"}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    colors = {"C0": "#adb5bd", "C1": "#7048e8", "C2": "#e8590c"}
    for ax, key in zip(axes, labels):
        st = [out["summary"][c][key] for c in CONFIGS]
        ax.bar(CONFIGS, [x["mean"] for x in st], yerr=[x["margin"] for x in st], capsize=4,
               color=[colors[c] for c in CONFIGS])
        ax.set_title(labels[key], fontsize=10)
    fig.suptitle(f"Task 4: C0 (OEL planner only), C1 (+CSP), C2 (+risk-aware costs), {out['n_days']} days, mean and 95% CI")
    save(fig, "task4_c0_c1_c2.png")
