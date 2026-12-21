"""Tables I to XIV exactly as they are printed in the IEEE report.

Numbers come from experiments/results/*.json and from the instance. Only Tables IV, V and XIII are
plain text (no experiment behind them). tables.py holds the longer tables with every column.
"""

from __future__ import annotations

import re
from typing import Any

from config.settings import PROPOSED_THIRD_TWIST, REPORTS_DIR, load_instance, stamp
from experiments.tables import load_result, markdown_table

ReportTable = tuple[str, str, list[str], list[list[Any]]]  # short key, title, header, rows
ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV")

FIGURES = (
    ("phase1_grid_0c94ebfd.png", "The instance"),
    ("part_a_benchmark.png", "Cost-map construction"),
    ("part_b_heuristics.png", "A* with different heuristics"),
    ("part_c_pruning.png", "Nodes per decision"),
    ("part_c_games.png", "Game outcomes"),
    ("part_e_30_scenarios.png", "30 route scenarios"),
    ("part_e_ablation.png", "Ablations"),
    ("part_e_ui_snapshot.png", "Map of the interface"),
)

SHORT_REQUESTS = {
    14: "Stop 9 does not exist",
    16: "Algorithm fast_astar does not exist",
    17: "Terrain lava does not exist",
    20: "“Stay out of water”, stop 3 last",
}


def _ci(stat: dict[str, float], digits: int = 1) -> str:
    return f"{stat['mean']:,.{digits}f} ± {stat['margin']:,.{digits}f}"


def _count_ci(count: int, interval: list[float]) -> str:
    return f"{count} [{100 * interval[0]:.1f}, {100 * interval[1]:.1f}]"


def _game_row(name: str, g: dict[str, Any]) -> list[str]:
    return [name, _count_ci(g["wins"], g["win_ci_95"]), _count_ci(g["draws"], g["draw_ci_95"]),
            _count_ci(g["losses"], g["loss_ci_95"])]


def _memory_cell(r: dict[str, Any]) -> str:
    return f"{r['cost']:.1f}" if r["found"] else "memory" if r["reason"] == "memory_limit" else "nodes"


def _what_happened(log: list[dict[str, Any]], number: int, validation: str) -> str:
    row = next((r for r in log if r["id"] == number and r["validation"] == validation), None)
    if row is None:
        return "correct"
    parts = []
    if row["runtime_error"]:
        parts.append(f"crash ({row['runtime_error'].split(':')[0]})")
    if row["validator_errors"]:
        parts.append("rejected, user informed")
    stopped = row["runtime_error"] or row["validator_errors"]
    # After a crash or rejection the missing follow-up call is a consequence, not a separate mistake.
    parts += [m for m in row["mistakes"] if not (stopped and m.startswith("wrong tool"))]
    parts += row["mistakes_in_rejected_calls"]
    # "plan_route(stop_order=[4])" becomes "stop_order = [4]", which fits a narrow column.
    return re.sub(r"\w+\((\w+)=(.*?)\)", r"\1 = \2", "; ".join(parts))


def build_report_tables() -> list[ReportTable]:
    instance, _ = load_instance()
    a, peas = load_result("part_a_benchmark.json"), load_result("part_a_peas.json")
    b, c, d = (load_result(f"part_{x}.json") for x in ("b_comparisons", "c_results", "d_results"))
    routes = load_result("route_30_scenarios.json")["configurations"]

    full = b["full_6_stops"]
    by_heuristic = {r["heuristic_name"]: r for r in full["astar_heuristics"]}
    ours, ucs = by_heuristic["twist_mst"], full["ucs"]
    six = [full["bfs"], ucs, full["greedy"], *(by_heuristic[h] for h in (
        "manhattan_min", "farthest_stop", "nearest_road", "manhattan_mst", "twist_mst", "weighted_twist_mst"))]
    memory = b["ids_vs_astar_memory"]["cases"]["stops 2, 4, 5"]
    memory_names = [k for k in memory[0] if k != "memory_limit_kb"]
    pruning, games = c["depth_pruning_comparison"], c["games_summary"]
    no_slip = c["slip_analysis"]["deterministic_assumption"]["games_if_moves_were_deterministic"]
    log, off, on = d["failure_log"], d["validation_disabled"], d["validation_enabled"]
    fewer = 100 * (1 - routes["A* twist_mst"]["nodes_expanded"]["mean"] / routes["UCS"]["nodes_expanded"]["mean"])
    size = instance["grid_size"]

    return [
        ("inst", f"Parameters of Instance {instance['instance_id']}", ["Parameter", "Value"], [
            ["Instance ID", instance["instance_id"]],
            ["Grid", f"{size}×{size}"],
            ["Terrain costs", ", ".join(f"{k} = {v}" for k, v in instance["terrain_cost"].items())],
            ["Obstacle density", instance["obstacle_density"]],
            ["Slip probability", instance["slip_probability"]],
            ["Rival", f"{instance['adversary'].capitalize()} (depth {instance['adversary_search_depth']})"],
            ["Twists", ", ".join([*instance["twists"], PROPOSED_THIRD_TWIST])]]),
        ("peas", f"PEAS Description for Instance {instance['instance_id']}", ["Element", "Description"],
         [[k.split("_")[0], text] for k, text in peas["peas"].items()]),
        ("env", "Environment Classification with Twists", ["Property", "Class", "Justification"],
         [[k.replace("_", " "), v["classification"], v["justification"]]
          for k, v in peas["environment_classification"].items()]),
        ("twists", "Where Each Twist Affects the System", ["Twist", "Where it enters the model", "Agent response"], [
            ["wind_drift", "Planning cost (expected surcharge) and simulator",
             "Route on cheaper expected cost; replan after a push"],
            ["one_way_streets", "Legal moves and the road distances inside the heuristic", "Detours without dead ends"],
            ["random_temporary_ road_blocks", "Clock in the search state, WAIT action",
             "Wait or detour, whichever is cheaper"]]),
        ("props", "Properties of the Implemented Planners", ["Planner", "Complete", "Cost-optimal", "Time", "Space"], [
            ["BFS", "Yes", "Unit costs only", "O(b^d)", "O(b^d)"],
            ["UCS", "Yes", "Yes", "O(b^(1+C*/ε))", "O(b^(1+C*/ε))"],
            ["DLS", "If l ≥ d", "No", "O(b^l)", "O(bl)"],
            ["IDS", "Yes", "Unit costs only", "O(b^d)", "O(bd)"],
            ["Greedy", "With cycle check", "No", "O(b^m)", "O(b^m)"],
            ["A*", "Yes", "If h admissible", "Exponential", "Exponential"]]),
        ("six", "All Six Stops in One Search", ["Alg.", "Heuristic", "Cost", "Nodes", "Time (ms)", "Mem. (KB)"],
         [[r["algorithm"], r["heuristic_name"].replace("none", "–"), f"{r['cost']:.1f}", f"{r['nodes_expanded']:,}",
           f"{r['runtime_ms']:.0f}", f"{r['peak_memory_kb']:,.0f}"] for r in six]),
        ("one", "All Six Algorithms on One Stop", ["Algorithm", "Cost", "Steps", "Nodes", "Mem. (KB)"],
         [[r["algorithm"], f"{r['cost']:.1f}", r["steps"], f"{r['nodes_expanded']:,}", f"{r['peak_memory_kb']:.1f}"]
          for r in b["all_six_algorithms_subproblem"]]),
        ("mem", "Route Cost under a Memory Limit (Stops 2, 4, 5)", ["Limit (KB)", *memory_names],
         [[f"{r['memory_limit_kb']:.0f}", *(_memory_cell(r[n]) for n in memory_names)] for r in memory]),
        ("prune", "Average Nodes per Decision",
         ["Depth", "Minimax", "α-β, no ordering", "Saved", "α-β, ours", "Saved"],
         [[r["depth"], r["minimax_nodes"], r["alpha_beta_unordered_nodes"], f"{r['saved_unordered_pct']:.1f}%",
           r["alpha_beta_nodes"], f"{r['saved_pct']:.1f}%"] for r in pruning]),
        ("games", f"Outcomes of {games['n_games']} Games [95% Wilson Interval in %]", ["Setting", "Win", "Draw", "Loss"],
         [_game_row("Our instance", games), _game_row("No slip, no wind", no_slip),
          *(_game_row(f"Slip {r['slip_probability']}", r) for r in c["slip_sensitivity"]
            if r["slip_probability"] != instance["slip_probability"]),
          *(_game_row(k.capitalize(), v) for k, v in c["rival_type_comparison"].items() if k != c["adversary"])]),
        ("log", "Every Mistake, Rejection and Crash in 20 Requests",
         ["No.", "Request", "Validation off", "Validation on"],
         [[i, SHORT_REQUESTS.get(i, next(r["request"] for r in log if r["id"] == i)),
           _what_happened(log, i, "off"), _what_happened(log, i, "on")] for i in sorted({r["id"] for r in log})]),
        ("thirty", "30 Scenarios (Mean ± 95% CI)", ["Configuration", "Cost", "Nodes", "Time (ms)"],
         [[k, _ci(v["cost"]), _ci(v["nodes_expanded"], 0), _ci(v["runtime_ms"])] for k, v in routes.items()]),
        ("stake", "Stakeholders, Harms, and Safeguards", ["Stakeholder", "Possible harm", "Main safeguard"], [
            ["Customers", "Delayed critical parcels", "Reactive replanning"],
            ["Pedestrians and motorists", "One-way violations; entering closed roads", "Hard transition-model enforcement"],
            ["Fleet operators", "Excess wear; liability", "Validation; operator transparency"]]),
        ("sum", "Summary of Key Results", ["Part", "Main result"], [
            ["A", f"NumPy cost map {a['speedup']}× faster than Python loops"],
            ["B", f"twist_mst: optimal cost {ours['cost']} with {ours['nodes_expanded']} nodes; "
                  f"UCS needs {ucs['nodes_expanded']:,}"],
            ["C", f"Alpha-Beta saves {pruning[-1]['saved_pct']:.1f}% at depth {pruning[-1]['depth']}; "
                  f"{games['wins']} wins, {games['draws']} draws, {games['losses']} losses"],
            ["D", f"{on['correct']}/20 correct with validation, {off['correct']}/20 without; "
                  f"crashes {off['runtime_crashes']} → {on['runtime_crashes']}"],
            ["E", f"30 scenarios: {fewer:.1f}% fewer nodes than UCS at the same cost"]]),
    ]


def save_report_tables() -> None:
    """Write the tables of the IEEE report, and the list of its figures, to reports/report_tables.md."""
    parts = ["# Tables and figures of the IEEE report\n"]
    for number, (_, title, header, rows) in zip(ROMAN, build_report_tables()):
        parts.append(markdown_table(f"Table {number}. {title}", header, rows))
    figures = [[f"Fig. {i}", title, f"[{name}]({name})"] for i, (name, title) in enumerate(FIGURES, start=1)]
    parts.append(markdown_table("Figures", ["Number", "Content", "File"], figures))
    (REPORTS_DIR / "report_tables.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"Tables I to XIV of the report are in reports/report_tables.md | {stamp()}")
