"""Part C experiments: weight tuning, pruning, 30 games, slip analysis, and rival types."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from itertools import product
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from config.plotting import save_stamped
from config.settings import (
    GAME_MAX_STEPS,
    RIVAL_ALERT_DISTANCE,
    RIVAL_MOVE_PERIOD,
    SEED_BASE,
    save_json,
    stamp,
)
from environment.world import RIVAL_TYPES, GridWorld
from experiments.stats import mean_ci_95, wilson_ci_95
from part_c.alpha_beta import alpha_beta_search
from part_c.episode import DeliveryEpisode
from part_c.evaluation import EvalWeights, manhattan, save_tuned_weights
from part_c.game_state import GameState
from part_c.minimax import minimax_search

TUNING_SEED = SEED_BASE + 10_000  # tuning games never reuse the seeds of the evaluation games
N_PRUNING_STATES = 60


def play_games(
    world: GridWorld, weights: EvalWeights, n_games: int, first_seed: int = SEED_BASE, **kwargs: Any
) -> list[DeliveryEpisode]:
    """Play ``n_games`` complete runs with seeds first_seed, first_seed + 1, ..."""
    games = []
    for i in range(n_games):
        game = DeliveryEpisode(world, seed=first_seed + i, weights=weights, **kwargs)
        game.run()
        games.append(game)
    return games


def summarize_games(games: list[DeliveryEpisode]) -> dict[str, Any]:
    """Win = all parcels delivered, loss = intercepted, draw = out of time."""
    n = len(games)
    count = Counter(game.status for game in games)
    wins, losses, draws = count["all_delivered"], count["intercepted"], count["out_of_time"]
    return {
        "n_games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": round(wins / n, 4),
        "win_ci_95": wilson_ci_95(wins, n),
        "draw_rate": round(draws / n, 4),
        "draw_ci_95": wilson_ci_95(draws, n),
        "loss_rate": round(losses / n, 4),
        "loss_ci_95": wilson_ci_95(losses, n),
        "deliveries": mean_ci_95([len(g.delivered_order) for g in games]),
        "steps": mean_ci_95([g.time_step for g in games]),
    }


def tune_weights(world: GridWorld, n_games: int = 20) -> tuple[EvalWeights, list[dict[str, Any]]]:
    """Grid search over the three weights that trade delivery speed against safety."""
    results = []
    for w_stop, w_rival, w_goal in product((30.0, 60.0, 120.0), (20.0, 45.0, 90.0), (5.0, 20.0, 60.0)):
        weights = EvalWeights(w_stop_dist=w_stop, w_rival_dist=w_rival, w_rival_goal=w_goal)
        games = play_games(world, weights, n_games, first_seed=TUNING_SEED)
        results.append(
            {
                "weights": asdict(weights),
                "n_games": n_games,
                "wins": sum(g.status == "all_delivered" for g in games),
                "losses": sum(g.status == "intercepted" for g in games),
                "avg_deliveries": round(float(np.mean([len(g.delivered_order) for g in games])), 2),
            }
        )
    # Most wins first; ties are broken by the average number of deliveries.
    results.sort(key=lambda r: (-r["wins"], -r["avg_deliveries"]))
    return EvalWeights(**results[0]["weights"]), results


def sample_close_states(world: GridWorld, n: int) -> list[GameState]:
    """Random positions in which the local game would really be played (rival within range)."""
    rng = np.random.default_rng(SEED_BASE)
    cells = sorted(world.road_distance(world.delivery_stops[0]))
    states: list[GameState] = []
    while len(states) < n:
        agent, rival = (cells[int(i)] for i in rng.integers(0, len(cells), size=2))
        if 1 <= manhattan(agent, rival) <= RIVAL_ALERT_DISTANCE and agent not in world.delivery_stops:
            mask = int(rng.integers(0, (1 << len(world.delivery_stops)) - 1))
            states.append(GameState(agent, rival, mask, True, 0, GAME_MAX_STEPS))
    return states


def compare_pruning(world: GridWorld, weights: EvalWeights) -> list[dict[str, Any]]:
    """Average node counts of Minimax, ordered Alpha-Beta and unordered Alpha-Beta per depth."""
    world.temp_blocks.reset(seed=SEED_BASE)
    states = sample_close_states(world, N_PRUNING_STATES)
    rows = []
    for depth in range(2, world.adversary_depth + 1):
        minimax, ordered, unordered = [], [], []
        for state in states:
            _, v_mm, n_mm = minimax_search(world, state, depth, weights)
            _, v_ab, n_ab = alpha_beta_search(world, state, depth, weights)
            _, v_un, n_un = alpha_beta_search(world, state, depth, weights, ordered=False)
            assert abs(v_mm - v_ab) < 1e-9 and abs(v_mm - v_un) < 1e-9, "Pruning changed the value!"
            minimax.append(n_mm)
            ordered.append(n_ab)
            unordered.append(n_un)
        n = len(states)
        rows.append(
            {
                "depth": depth,
                "n_positions": n,
                "minimax_nodes": round(sum(minimax) / n, 1),
                "alpha_beta_nodes": round(sum(ordered) / n, 1),
                "alpha_beta_unordered_nodes": round(sum(unordered) / n, 1),
                "saved_pct": round(100 * (1 - sum(ordered) / sum(minimax)), 2),
                "saved_unordered_pct": round(100 * (1 - sum(unordered) / sum(minimax)), 2),
                "positions_where_ordering_was_worse": sum(o > u for o, u in zip(ordered, unordered)),
            }
        )
    return rows


def analyse_slips(
    world: GridWorld, weights: EvalWeights, stochastic: list[DeliveryEpisode], n_games: int
) -> dict[str, Any]:
    """How often replanning happens, what slips cost, and what the deterministic search gets wrong."""
    deterministic = play_games(world, weights, n_games, stochastic=False)

    # Clean cost comparison: no rival, and only runs in which both versions delivered everything.
    free_slip = play_games(world, weights, n_games, with_rival=False, max_steps=400)
    free_det = play_games(world, weights, n_games, with_rival=False, max_steps=400, stochastic=False)
    pairs = [(s, d) for s, d in zip(free_slip, free_det) if s.status == d.status == "all_delivered"]

    moves = sum(g.game_moves for g in stochastic)
    wrong = sum(g.game_mispredictions for g in stochastic)
    return {
        "replans_per_game_by_cause": {
            cause: mean_ci_95([g.replans[cause] for g in stochastic]) for cause in stochastic[0].replans
        },
        "replans_per_game_total": mean_ci_95([g.total_replans for g in stochastic]),
        "total_slips": sum(g.slips for g in stochastic),
        "slips_that_ended_the_game": sum(g.slips - g.replans["slip"] for g in stochastic),
        "slip_replans_by_planner": sum(g.replans["slip"] - g.slip_replans_near_rival for g in stochastic),
        "slip_replans_by_game_search": sum(g.slip_replans_near_rival for g in stochastic),
        "total_wind_drifts": sum(g.wind_drifts for g in stochastic),
        "extra_cost_per_slip": mean_ci_95([x for g in free_slip for x in g.slip_extra_costs]),
        "rival_free_pairs_completed": len(pairs),
        "rival_free_cost_with_slip_and_wind": mean_ci_95([s.total_cost for s, _ in pairs]),
        "rival_free_cost_deterministic": mean_ci_95([d.total_cost for _, d in pairs]),
        "rival_free_extra_cost": mean_ci_95([s.total_cost - d.total_cost for s, d in pairs]),
        "deterministic_assumption": {
            "moves_chosen_by_alpha_beta": moves,
            "moves_that_landed_elsewhere": wrong,
            "misprediction_rate": round(wrong / moves, 4) if moves else None,
            "losses_total": sum(g.status == "intercepted" for g in stochastic),
            "losses_on_a_step_with_slip_or_wind": sum(
                g.status == "intercepted" and g.last_move_deviated for g in stochastic
            ),
            "games_if_moves_were_deterministic": summarize_games(deterministic),
        },
    }


def slip_sensitivity(world: GridWorld, weights: EvalWeights, n_games: int) -> list[dict[str, Any]]:
    """What happens when the slip probability changes (a likely viva question)."""
    original = world.slip_probability
    rows = []
    for slip in (0.0, 0.15, original, 0.5):
        world.slip_probability = slip
        rows.append({"slip_probability": slip, **summarize_games(play_games(world, weights, n_games))})
    world.slip_probability = original
    return rows


def compare_rival_types(world: GridWorld, weights: EvalWeights, n_games: int) -> dict[str, Any]:
    """The same games against each rival type, to show that the type changes behaviour."""
    original = world.adversary_type
    table = {}
    for rival_type in RIVAL_TYPES:
        world.set_rival_type(rival_type)
        table[rival_type] = summarize_games(play_games(world, weights, n_games))
    world.set_rival_type(original)
    return table


def run_part_c_experiments(
    world: GridWorld, n_games: int = 30, save_outputs: bool = True, tuning_games: int = 20
) -> dict[str, Any]:
    """Run all Part C experiments; tuning comes first because everything else uses its weights."""
    best_weights, tuning = tune_weights(world, tuning_games)
    if save_outputs:
        save_tuned_weights(best_weights, stamp())

    pruning = compare_pruning(world, best_weights)
    games = play_games(world, best_weights, n_games)
    summary: dict[str, Any] = {
        "stamp": stamp(),
        "instance_id": world.instance["instance_id"],
        "adversary": world.adversary_type,
        "adversary_depth": world.adversary_depth,
        "rival_move_period": RIVAL_MOVE_PERIOD,
        "max_steps": GAME_MAX_STEPS,
        "weight_tuning": tuning,
        "best_weights": asdict(best_weights),
        "depth_pruning_comparison": pruning,
        "games_summary": summarize_games(games),
        "slip_analysis": analyse_slips(world, best_weights, games, n_games),
        "slip_sensitivity": slip_sensitivity(world, best_weights, n_games),
        "rival_type_comparison": compare_rival_types(world, best_weights, n_games),
    }
    if save_outputs:
        save_json("part_c_results.json", summary)
        _plot_pruning(pruning)
        _plot_games(summary)
    return summary


def _plot_pruning(rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.4))
    x = np.arange(len(rows))
    series = (
        ("minimax_nodes", "Minimax", "#d95f02"),
        ("alpha_beta_unordered_nodes", "Alpha-Beta (no ordering)", "#7570b3"),
        ("alpha_beta_nodes", "Alpha-Beta (our ordering)", "#1b9e77"),
    )
    for k, (key, label, color) in enumerate(series):
        bars = ax.bar(x + (k - 1) * 0.27, [r[key] for r in rows], width=0.27, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(x, [f"Depth {r['depth']}" for r in rows])
    ax.set_ylabel("Nodes visited (mean per position)")
    ax.set_title(f"Part C: node counts over {rows[0]['n_positions']} close positions")
    ax.legend()
    save_stamped(fig, "part_c_pruning.png")


def _plot_games(summary: dict[str, Any]) -> None:
    groups = [(f"slip = {r['slip_probability']}", r) for r in summary["slip_sensitivity"]]
    groups += list(summary["rival_type_comparison"].items())
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bottom = np.zeros(len(groups))
    for key, color in (("wins", "#1b9e77"), ("draws", "#bdbdbd"), ("losses", "#d95f02")):
        values = np.array([g[key] for _, g in groups])
        bars = ax.bar([name for name, _ in groups], values, bottom=bottom, label=key.capitalize(), color=color)
        ax.bar_label(bars, labels=[str(v) if v else "" for v in values], label_type="center", fontsize=9)
        bottom += values
    ax.axvline(len(summary["slip_sensitivity"]) - 0.5, color="black", lw=0.8, ls=":")
    ax.set_ylabel(f"Games (out of {groups[0][1]['n_games']})")
    ax.set_title(f"Part C: outcomes by slip probability ({summary['adversary']}) and by rival type")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    save_stamped(fig, "part_c_games.png")
