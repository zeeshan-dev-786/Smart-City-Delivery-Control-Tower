"""Task 1: games against the rival with the window game, plus the experiments for the report.

A game is the OEL delivery run (depot -> all 6 stops in at most 150 steps, slips, wind, closures)
with one change: every move chosen by game search is chosen in the 7 x 7 window game.

* Van: follows its A* route while the rival is more than 5 cells away. Closer, it plays the window
  game as MAX (Alpha-Beta, depth from the instance). After every slip or wind push it re-plans.
* Rival (interceptor from the instance): close by, it plays the same window game as MIN; far
  away it searches as in the OEL. So the only difference to the OEL engine is the window.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from itertools import product
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from config.settings import GAME_MAX_STEPS, RIVAL_ALERT_DISTANCE, SEED_BASE
from experiments.stats import mean_ci_95, wilson_ci_95
from part_c.alpha_beta import alpha_beta_search
from part_c.episode import DeliveryEpisode
from part_c.evaluation import EvalWeights, load_tuned_weights, manhattan
from part_c.game_state import GameState
from part_c.minimax import minimax_search
from project.context import Context
from project.figures import save
from project.settings import save_result
from task1_rival.window import WINDOW_SIZE, fits, make_window

Cell = tuple[int, int]


class WindowGameEpisode(DeliveryEpisode):
    """The OEL episode, with every game-search decision made in the 7 x 7 window game."""

    window_size = WINDOW_SIZE

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.window_nodes: list[int] = []

    def _search_game(self, state: GameState) -> Cell | None:
        near = manhattan(state.agent_pos, state.rival_pos) <= RIVAL_ALERT_DISTANCE
        if not near or not fits(self.world, state.agent_pos, state.rival_pos, self.window_size):
            return super()._search_game(state)  # the rival far away: as in the OEL
        view = make_window(self.world, state.agent_pos, state.rival_pos, self.window_size)
        action, _, nodes = alpha_beta_search(view, state, self.world.adversary_depth, self.weights,
                                             avoid_cells=self.avoid_cells)
        self.window_nodes.append(nodes)
        return action


def play(ctx: Context, weights: EvalWeights, seeds: list[int], window: bool = True, **kw) -> list[DeliveryEpisode]:
    cls = WindowGameEpisode if window else DeliveryEpisode
    games = []
    for sd in seeds:
        g = cls(ctx.world, seed=sd, weights=weights, **kw)
        g.run()
        games.append(g)
    ctx.world.temp_blocks.reset()
    return games


def summarize(games: list[DeliveryEpisode]) -> dict[str, Any]:
    n = len(games)
    wins = sum(g.status == "all_delivered" for g in games)
    losses = sum(g.status == "intercepted" for g in games)
    draws = n - wins - losses
    steps = [g.time_step for g in games]
    replans = {cause: mean_ci_95([g.replans[cause] for g in games]) for cause in ("slip", "wind", "closure", "rival")}
    total = [sum(g.replans.values()) for g in games]
    out = {
        "n_games": n, "wins": wins, "draws": draws, "losses": losses,
        "win_rate": round(wins / n, 4), "win_ci_95": wilson_ci_95(wins, n),
        "draw_rate": round(draws / n, 4), "draw_ci_95": wilson_ci_95(draws, n),
        "loss_rate": round(losses / n, 4), "loss_ci_95": wilson_ci_95(losses, n),
        "deliveries": mean_ci_95([len(g.delivered_order) for g in games]),
        "steps": mean_ci_95(steps),
        "replans_per_game": mean_ci_95(total),
        "replans_per_100_steps": mean_ci_95([100 * t / max(1, s) for t, s in zip(total, steps)]),
        "replans_by_cause": replans,
        "slips_per_game": mean_ci_95([g.slips for g in games]),
        "extra_cost_per_slip": mean_ci_95([c for g in games for c in g.slip_extra_costs]),
        "game_moves_per_game": mean_ci_95([g.game_moves for g in games]),
        "losses_on_a_slip_or_push_step": sum(
            1 for g in games if g.status == "intercepted" and g.last_move_deviated),
    }
    nodes = [n for g in games for n in getattr(g, "window_nodes", [])]
    if nodes:
        out["window_nodes_per_decision"] = mean_ci_95(nodes)
    return out


def sample_close_states(ctx: Context, n: int, seed: int) -> list[GameState]:
    """Random positions in which the window game is really played (rival within 5 cells)."""
    rng = np.random.default_rng(seed)
    w = ctx.world
    cells = sorted(w.road_distance(w.delivery_stops[0]))
    states = []
    while len(states) < n:
        a, b = (cells[int(i)] for i in rng.integers(0, len(cells), size=2))
        if 1 <= manhattan(a, b) <= RIVAL_ALERT_DISTANCE and a not in w.delivery_stops and fits(w, a, b):
            mask = int(rng.integers(0, (1 << len(w.delivery_stops)) - 1))
            states.append(GameState(a, b, mask, True, 0, GAME_MAX_STEPS))
    return states


def compare_depths(ctx: Context, weights: EvalWeights, depths: list[int], n_states: int, seed: int) -> list[dict]:
    """Nodes searched by Minimax and Alpha-Beta (with and without our move ordering) per depth."""
    w = ctx.world
    w.temp_blocks.reset(seed=seed)
    rows = []
    for depth in depths:
        mm, ab, un, same = [], [], [], 0
        for st in sample_close_states(ctx, n_states, seed):
            view = make_window(w, st.agent_pos, st.rival_pos)
            _, v1, n1 = minimax_search(view, st, depth, weights)
            _, v2, n2 = alpha_beta_search(view, st, depth, weights)
            _, v3, n3 = alpha_beta_search(view, st, depth, weights, ordered=False)
            same += abs(v1 - v2) < 1e-9 and abs(v1 - v3) < 1e-9
            mm.append(n1)
            ab.append(n2)
            un.append(n3)
        rows.append({
            "depth": depth, "positions": n_states, "same_value_all_three": same,
            "minimax_nodes": mean_ci_95(mm), "alpha_beta_ordered_nodes": mean_ci_95(ab),
            "alpha_beta_unordered_nodes": mean_ci_95(un),
            "saved_ordered_pct": round(100 * (1 - sum(ab) / sum(mm)), 2),
            "saved_unordered_pct": round(100 * (1 - sum(un) / sum(mm)), 2),
        })
    return rows


def tune(ctx: Context, n_games: int, seed: int, quick: bool) -> tuple[EvalWeights, list[dict]]:
    """Small grid search over the weights that trade speed against safety (others fixed)."""
    base = load_tuned_weights()
    grid = product((30.0, 60.0, 120.0), (20.0, 45.0, 90.0)) if not quick else product((60.0,), (20.0, 45.0))
    rows = []
    for w_stop, w_rival in grid:
        wts = replace(base, w_stop_dist=w_stop, w_rival_dist=w_rival)
        games = play(ctx, wts, [seed + i for i in range(n_games)])
        rows.append({"weights": asdict(wts), "n_games": n_games,
                     "wins": sum(g.status == "all_delivered" for g in games),
                     "losses": sum(g.status == "intercepted" for g in games),
                     "avg_deliveries": round(float(np.mean([len(g.delivered_order) for g in games])), 3)})
    rows.sort(key=lambda r: (-r["wins"], r["losses"], -r["avg_deliveries"]))
    return EvalWeights(**rows[0]["weights"]), rows


def run_task1(ctx: Context, quick: bool = False) -> dict[str, Any]:
    s = ctx.settings
    depths = list(range(2, max(5, s.adversary_search_depth + 1) + 1))
    n_states = 10 if quick else 40
    n_tune, n_final = (2, 6) if quick else (20, 40)
    weights, tuning = tune(ctx, n_tune, s.seed + 1000, quick)
    # The OEL's own game seeds (its first 30 games are our first 30), for a paired comparison.
    seeds = [SEED_BASE + i for i in range(n_final)]

    window_games = play(ctx, weights, seeds)
    full_board = play(ctx, weights, seeds, window=False)
    old_slip = ctx.world.slip_probability
    ctx.world.slip_probability = 0.0
    no_slip = play(ctx, weights, seeds)
    ctx.world.slip_probability = old_slip
    old_type = ctx.world.adversary_type
    rival_types = {}
    for t in ("chaser", "blocker", "interceptor"):
        ctx.world.adversary_type = t
        rival_types[t] = summarize(play(ctx, weights, seeds))
    ctx.world.adversary_type = old_type

    out = {
        "window_size": WINDOW_SIZE, "rival": s.adversary, "search_depth": s.adversary_search_depth,
        "slip_probability": s.slip_probability, "alert_distance": RIVAL_ALERT_DISTANCE,
        "max_steps": GAME_MAX_STEPS,
        "depth_comparison": compare_depths(ctx, weights, depths, n_states, s.seed + 1100),
        "tuning": tuning, "selected_weights": asdict(weights),
        "games": summarize(window_games),
        "full_board_same_seeds": summarize(full_board),
        "no_slip_same_seeds": summarize(no_slip),
        "rival_types": rival_types,
    }
    save_result("task1_rival.json", out, s)
    _plots(out)
    return out


def _plots(out: dict[str, Any]) -> None:
    rows = out["depth_comparison"]
    fig, ax = plt.subplots(figsize=(7, 4))
    d = [r["depth"] for r in rows]
    for key, label, c in (("minimax_nodes", "Minimax", "#d6336c"),
                          ("alpha_beta_unordered_nodes", "Alpha-Beta, no ordering", "#adb5bd"),
                          ("alpha_beta_ordered_nodes", "Alpha-Beta, our ordering", "#0f6e70")):
        m = [r[key]["mean"] for r in rows]
        e = [r[key]["margin"] for r in rows]
        ax.errorbar(d, m, yerr=e, fmt="o-", capsize=3, color=c, label=label)
    ax.set_yscale("log")
    ax.set_xticks(d)
    ax.set_xlabel("search depth (plies)")
    ax.set_ylabel("nodes per decision (log)")
    ax.set_title(f"Task 1: nodes searched in the 7x7 window game ({rows[0]['positions']} positions, 95% CI)")
    ax.legend()
    save(fig, "task1_nodes_per_depth.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    groups = [("Window game", out["games"]), ("Full board (OEL)", out["full_board_same_seeds"]),
              ("Window, no slips", out["no_slip_same_seeds"])]
    x = np.arange(3)
    for j, (res, c) in enumerate((("win", "#0f6e70"), ("draw", "#adb5bd"), ("loss", "#d6336c"))):
        rates = [g[f"{res}_rate"] for _, g in groups]
        lo = [g[f"{res}_rate"] - g[f"{res}_ci_95"][0] for _, g in groups]
        hi = [g[f"{res}_ci_95"][1] - g[f"{res}_rate"] for _, g in groups]
        ax.bar(x + (j - 1) * 0.26, rates, 0.26, yerr=[lo, hi], capsize=3, color=c, label=res)
    ax.set_xticks(x, [g for g, _ in groups])
    ax.set_ylabel("share of games")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title(f"Task 1: {out['games']['n_games']} games vs the {out['rival']} (Wilson 95% CI)")
    save(fig, "task1_outcomes.png")
