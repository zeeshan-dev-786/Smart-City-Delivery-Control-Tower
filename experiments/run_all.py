"""Runs every experiment of Parts A to E, one after the other, and saves all results.

Outputs: experiments/results/*.json (numbers), reports/*.png (figures), reports/tables.md (all
result tables), reports/report_tables.md (Tables I to XIV of the IEEE report).
Close other programs first: Parts A, B and E measure runtimes.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")  # figures are only saved, so no window system is needed

from config.plotting import save_figure
from config.settings import save_json, stamp
from environment.world import GridWorld
from experiments.ablation import run_ablation_studies
from experiments.report_tables import save_report_tables
from experiments.route_experiments import run_route_30_scenarios
from experiments.tables import save_tables
from part_a.peas import get_part_a_formalisation
from part_a.world_model import benchmark_cost_map
from part_b.comparisons import run_part_b_comparisons
from part_c.episode import DeliveryEpisode
from part_c.game_experiments import run_part_c_experiments
from part_d.llm_experiments import run_part_d_experiments
from part_e.visualizer import render_episode_figure, render_instance_figure


def _part_a(world: GridWorld) -> None:
    save_figure(render_instance_figure(world), f"phase1_grid_{world.instance['instance_id']}.png")
    benchmark_cost_map(world)
    save_json("part_a_peas.json", get_part_a_formalisation(world))


def _ui_snapshot(world: GridWorld) -> None:
    """The map of the UI in the middle of a run: at least 25 steps done and a route planned."""
    episode = DeliveryEpisode(world)
    while episode.step() == "running":
        if episode.time_step >= 25 and episode.planned_actions:
            break
    save_figure(render_episode_figure(episode), "part_e_ui_snapshot.png")


def run_all_experiments(live_llm: bool = False, part: str = "") -> None:
    """Run all stages, or only those of one part ("A" to "E").

    Every stage gets a fresh world, so no stage can influence another one.
    """
    stages = [
        ("Part A: instance map, cost-map benchmark, PEAS", _part_a),
        ("Part B: planners, heuristic checks, memory limit, closures", run_part_b_comparisons),
        ("Part C: pruning, tuning, 30 games, slip analysis", run_part_c_experiments),
        ("Part D: 20 dispatcher requests", lambda world: run_part_d_experiments(world, refresh=live_llm)),
        ("Part E: 30 route scenarios", run_route_30_scenarios),
        ("Part E: ablation studies", run_ablation_studies),
        ("Part E: UI snapshot", _ui_snapshot),
    ]
    stages = [stage for stage in stages if stage[0].startswith(f"Part {part.upper()}")]
    print(stamp())
    for number, (title, run) in enumerate(stages, start=1):
        started = time.perf_counter()
        print(f"[{number}/{len(stages)}] {title} ... | {stamp()}", flush=True)
        run(GridWorld.from_config())
        print(f"      done in {time.perf_counter() - started:.0f} s | {stamp()}", flush=True)
    save_tables()
    save_report_tables()
    print("All experiments complete:", stamp())
