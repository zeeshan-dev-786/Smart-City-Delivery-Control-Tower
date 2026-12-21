"""Turns the saved JSON results into tables; every table carries the group stamp."""

from __future__ import annotations

import json
from typing import Any

from config.settings import REPORTS_DIR, RESULTS_DIR, stamp

Table = tuple[str, list[str], list[list[Any]]]  # title, header, rows


def load_result(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def _ci(stat: dict[str, float], digits: int = 1) -> str:
    return f"{stat['mean']:.{digits}f} ± {stat['margin']:.{digits}f}"


def _share(count: int, n: int, interval: list[float]) -> str:
    return f"{count}/{n} = {100 * count / n:.1f}% [{100 * interval[0]:.1f}, {100 * interval[1]:.1f}]"


def _planner_row(r: dict[str, Any]) -> list[Any]:
    cost = f"{r['cost']:.2f}" if r["found"] else "not found"
    return [r["algorithm"], r["heuristic_name"], cost, r["steps"], r["nodes_expanded"],
            f"{r['runtime_ms']:.1f}", f"{r['peak_memory_kb']:.1f}"]


def _memory_cell(r: dict[str, Any]) -> str:
    return f"cost {r['cost']:.1f} ({r['nodes_expanded']} nodes)" if r["found"] else f"stopped: {r['reason']}"


def _game_row(name: Any, g: dict[str, Any]) -> list[Any]:
    n = g["n_games"]
    return [name, *(_share(g[k + "s"] if k != "loss" else g["losses"], n, g[k + "_ci_95"]) for k in ("win", "draw", "loss")),
            _ci(g["deliveries"])]


def build_tables() -> list[Table]:
    """All result tables of Parts A to E, built from experiments/results/*.json."""
    a = load_result("part_a_benchmark.json")
    b = load_result("part_b_comparisons.json")
    c = load_result("part_c_results.json")
    d = load_result("part_d_results.json")
    routes = load_result("route_30_scenarios.json")
    ablation = load_result("ablation_results.json")
    planner_head = ["Algorithm", "Heuristic", "Cost", "Steps", "Nodes", "Time (ms)", "Peak memory (KB)"]
    game_head = ["Games", "Wins [95% CI]", "Draws [95% CI]", "Losses [95% CI]", "Deliveries"]

    full = b["full_6_stops"]
    tables: list[Table] = [
        ("Part A: cost-map construction", ["Method", "Average time (ms)"],
         [["Python loops", a["python_avg_ms"]], ["NumPy", a["numpy_avg_ms"]], ["Speed-up", f"{a['speedup']}x"]]),
        ("Part B: planners on all 6 stops", planner_head,
         [_planner_row(r) for r in (full["bfs"], full["ucs"], full["greedy"], *full["astar_heuristics"])]),
        ("Part B: all six planners on one stop", planner_head,
         [_planner_row(r) for r in b["all_six_algorithms_subproblem"]]),
        ("Part B: heuristic checks against the true remaining cost",
         ["Heuristic", "h(start)", "True cost", "States", "Overestimates", "Transitions", "Consistency violations"],
         [[r["heuristic"], f"{r['h_start']:.1f}", r["true_cost_start"], r["states_checked"], r["overestimates"],
           r["transitions_checked"], r["consistency_violations"]] for r in full["heuristic_verification"]]),
    ]
    for case, rows in b["ids_vs_astar_memory"]["cases"].items():
        names = [k for k in rows[0] if k != "memory_limit_kb"]
        tables.append((f"Part B: search under a memory limit ({case})", ["Limit (KB)", *names],
                       [[r["memory_limit_kb"], *(_memory_cell(r[n]) for n in names)] for r in rows]))
    demo = b["closure_demo"]
    tables.append(("Part B: waiting or detouring at a temporary closure", ["Situation", "Cost", "Steps", "Waits"],
                   [[k.replace("_", " "), v["cost"], v["steps"], v["waits"]] for k, v in demo.items()
                    if isinstance(v, dict)]))

    slips = c["slip_analysis"]
    det = slips["deterministic_assumption"]
    tables += [
        ("Part C: average nodes per decision",
         ["Depth", "Minimax", "Alpha-Beta without ordering", "Saved", "Alpha-Beta with our ordering", "Saved"],
         [[r["depth"], r["minimax_nodes"], r["alpha_beta_unordered_nodes"], f"{r['saved_unordered_pct']}%",
           r["alpha_beta_nodes"], f"{r['saved_pct']}%"] for r in c["depth_pruning_comparison"]]),
        ("Part C: weight tuning (separate tuning games)", ["Weights", "Wins", "Losses", "Average deliveries"],
         [[", ".join(f"{k[2:]}={v:g}" for k, v in r["weights"].items()), r["wins"], r["losses"], r["avg_deliveries"]]
          for r in c["weight_tuning"]]),
        ("Part C: games against the rival", game_head,
         [_game_row("assigned instance", c["games_summary"]),
          _game_row("no slip, no wind", det["games_if_moves_were_deterministic"]),
          *(_game_row(f"rival = {k}", v) for k, v in c["rival_type_comparison"].items()),
          *(_game_row(f"slip = {r['slip_probability']}", r) for r in c["slip_sensitivity"])]),
        ("Part C: what slips cost", ["Quantity", "Value"],
         [*([f"Replans per game caused by {k}", _ci(v)] for k, v in slips["replans_per_game_by_cause"].items()),
          ["Replans per game, all causes", _ci(slips["replans_per_game_total"])],
          ["Slips / wind drifts in 30 games", f"{slips['total_slips']} / {slips['total_wind_drifts']}"],
          ["Slips that ended the game, so no new plan was needed", slips["slips_that_ended_the_game"]],
          ["Slip replans done by the planner / left to Alpha-Beta near the rival",
           f"{slips['slip_replans_by_planner']} / {slips['slip_replans_by_game_search']}"],
          ["Extra cost per slip", _ci(slips["extra_cost_per_slip"], 2)],
          ["Delivery cost without slip and wind (no rival)", _ci(slips["rival_free_cost_deterministic"])],
          ["Delivery cost with slip and wind (no rival)", _ci(slips["rival_free_cost_with_slip_and_wind"])],
          ["Alpha-Beta moves that landed somewhere else",
           f"{det['moves_that_landed_elsewhere']}/{det['moves_chosen_by_alpha_beta']} = {100 * det['misprediction_rate']:.1f}%"],
          ["Losses on a step with slip or wind",
           f"{det['losses_on_a_step_with_slip_or_wind']}/{det['losses_total']}"]]),
    ]

    off, on, direct = d["validation_disabled"], d["validation_enabled"], d["direct_vs_llm_routing"]
    tables += [
        (f"Part D: 20 requests ({d['backend']})", ["Quantity", "Validation off", "Validation on"],
         [["Correct [95% CI]", _share(off["correct"], 20, off["correct_ci_95"]), _share(on["correct"], 20, on["correct_ci_95"])],
          ["Crashes", off["runtime_crashes"], on["runtime_crashes"]],
          ["Requests stopped by the validator", off["validator_rejections"], on["validator_rejections"]],
          ["Average tool calls", off["avg_tool_calls"], on["avg_tool_calls"]]]),
        ("Part D: direct planner and LLM on the routing requests", ["Quantity", "Direct planner", "LLM dispatcher"],
         [["Successful routes", f"{direct['direct_successes']}/{direct['routing_cases']}",
           f"{direct['llm_successes']}/{direct['routing_cases']}"],
          ["Mean cost where both succeed", direct["mean_cost_direct"], direct["mean_cost_llm"]],
          ["Tool calls per request", 1.0, direct["avg_llm_tool_calls"]]]),
        ("Part D: log of every mistake, rejection and crash", ["Request", "Validation", "Text", "What happened"],
         [[r["id"], r["validation"], r["request"],
           "; ".join([*r["mistakes"], *(f"in the rejected call: {m}" for m in r["mistakes_in_rejected_calls"]), *(f"rejected: {e}" for e in r["validator_errors"]),
                      *([f"crash: {r['runtime_error']}"] if r["runtime_error"] else [])])] for r in d["failure_log"]]),
        ("Part E: 30 route scenarios, mean ± 95% CI",
         ["Configuration", "Solved", "Cost", "Above optimum (%)", "Nodes", "Time (ms)", "Peak memory (KB)"],
         [[k, v["n_solved"], *(_ci(v[m]) for m in
                               ("cost", "gap_to_optimal_pct", "nodes_expanded", "runtime_ms", "peak_memory_kb"))]
          for k, v in routes["configurations"].items()]),
        ("Part E: heuristic ablation, 30 scenarios", ["Heuristic", "Variant", "Nodes", "Time (ms)", "Saved by full heuristic"],
         [[k, v["variant"], _ci(v["nodes_expanded"]), _ci(v["runtime_ms"]), f"{v['full_heuristic_saves_pct']}%"]
          for k, v in ablation["heuristic_ablation_30_scenarios"].items()]),
        ("Part E: twist ablation, 30 simulated deliveries", ["Setting", "Completed", "Cost", "Steps", "Closure replans"],
         [[k, v["completed"], _ci(v["cost"]), _ci(v["steps"]), _ci(v["closure_replans"])]
          for k, v in ablation["twist_ablation_30_runs"].items()]),
    ]
    return tables


def markdown_table(title: str, header: list[str], rows: list[list[Any]]) -> str:
    """One table in Markdown, with its title above and the group stamp below."""
    lines = [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |" for row in rows]
    return "\n".join([*lines, "", f"*{stamp()}*", ""])


def save_tables() -> None:
    """Write every table to reports/tables.md and print it."""
    parts = ["# Result tables\n"]
    for number, (title, header, rows) in enumerate(build_tables(), start=1):
        parts.append(markdown_table(f"{number}. {title}", header, rows))
    text = "\n".join(parts)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "tables.md").write_text(text, encoding="utf-8")
    print(text)
