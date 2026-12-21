"""Part E: Ablation studies: heuristic components, and the effect of each twist on full runs."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt

from config.plotting import save_stamped
from config.settings import PROPOSED_THIRD_TWIST, SEED_BASE, save_json, stamp
from environment.world import ONE_WAY_TWIST, WIND_TWIST, GridWorld
from experiments.route_experiments import generate_cms_scenarios
from experiments.stats import mean_ci_95
from part_b.astar import astar_search
from part_b.search_problem import DeliverySearchProblem, measure
from part_c.episode import DeliveryEpisode

HEURISTIC_VARIANTS = {
    "twist_mst": "full heuristic",
    "nearest_road": "without the MST",
    "manhattan_mst": "without road distances",
    "manhattan_min": "without both",
}
# A much heavier version of our third twist, to see where closures start to matter.
HEAVY_CLOSURES = {"prob_per_step": 1.0, "max_active": 40, "duration": 40}


def heuristic_ablation(world: GridWorld) -> dict[str, Any]:
    """Remove one component of twist_mst at a time on the same 30 scenarios."""
    world.temp_blocks.active_blocks.clear()
    scenarios = generate_cms_scenarios(world)
    table = {}
    for name, label in HEURISTIC_VARIANTS.items():
        runs = [
            measure(
                astar_search,
                lambda: DeliverySearchProblem(world, start=start, stops=stops),
                heuristic_name=name,
            )
            for start, stops in scenarios
        ]
        table[name] = {
            "variant": label,
            "nodes_expanded": mean_ci_95([r.nodes_expanded for r in runs]),
            "runtime_ms": mean_ci_95([r.runtime_ms for r in runs]),
            "cost": mean_ci_95([r.cost for r in runs]),
        }
    full = table["twist_mst"]["nodes_expanded"]["mean"]
    for row in table.values():
        row["full_heuristic_saves_pct"] = round(100 * (1 - full / row["nodes_expanded"]["mean"]), 2)
    return table


def twist_ablation(world: GridWorld, n_runs: int = 30) -> dict[str, Any]:
    """Full 6-stop deliveries without a rival, switching one twist at a time."""

    def rollouts(wind_aware: bool = True) -> dict[str, Any]:
        runs = []
        for i in range(n_runs):
            run = DeliveryEpisode(
                world, seed=SEED_BASE + i, with_rival=False, max_steps=400, wind_aware=wind_aware
            )
            run.run()
            runs.append(run)
        return {
            "completed": sum(r.status == "all_delivered" for r in runs),
            "cost": mean_ci_95([r.total_cost for r in runs]),
            "steps": mean_ci_95([r.time_step for r in runs]),
            "closure_replans": mean_ci_95([r.replans["closure"] for r in runs]),
        }

    table = {"all twists on": rollouts(), "planner ignores wind": rollouts(wind_aware=False)}
    for label, twist in (
        ("wind off", WIND_TWIST),
        ("one-way streets off", ONE_WAY_TWIST),
        ("closures off", PROPOSED_THIRD_TWIST),
    ):
        world.set_twist(twist, False)
        table[label] = rollouts()
        world.set_twist(twist, True)

    blocks = world.temp_blocks
    original = {name: getattr(blocks, name) for name in HEAVY_CLOSURES}
    for name, value in HEAVY_CLOSURES.items():
        setattr(blocks, name, value)
    table["heavy closures"] = rollouts()
    for name, value in original.items():
        setattr(blocks, name, value)
    blocks.reset(seed=SEED_BASE)
    return table


def run_ablation_studies(world: GridWorld, save_outputs: bool = True) -> dict[str, Any]:
    summary = {
        "stamp": stamp(),
        "heuristic_ablation_30_scenarios": heuristic_ablation(world),
        "twist_ablation_30_runs": twist_ablation(world),
        "heavy_closure_settings": HEAVY_CLOSURES,
    }
    if save_outputs:
        save_json("ablation_results.json", summary)
        _plot(summary)
    return summary


def _plot(summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    heuristics = summary["heuristic_ablation_30_scenarios"]
    twists = summary["twist_ablation_30_runs"]
    panels = (
        (axes[0], [f"{n}\n({r['variant']})" for n, r in heuristics.items()],
         [r["nodes_expanded"] for r in heuristics.values()], "Heuristic ablation: nodes expanded (95% CI)"),
        (axes[1], list(twists), [r["cost"] for r in twists.values()],
         "Twist ablation: cost per delivery run (95% CI)"),
    )
    for ax, labels, values, title in panels:
        ax.barh(
            labels,
            [v["mean"] for v in values],
            xerr=[v["margin"] for v in values],
            capsize=3,
            color=["#1b9e77"] + ["#bdbdbd"] * (len(labels) - 1),
        )
        ax.invert_yaxis()
        ax.set_title(title)
    save_stamped(fig, "part_e_ablation.png")
