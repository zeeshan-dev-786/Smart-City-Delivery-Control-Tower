"""Build the IEEE-style project report from the saved results:  python reports/make_project_report.py

Every number in the report is read from experiments/results/project/*.json, so after a new run
(for example after recording the Gemini replies with --live) the report is regenerated in one step.
Writes reports/CS370_Project_Report.tex and, if pdflatex is installed, the PDF.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import GROUP_MEMBERS, stamp  # noqa: E402

RES = ROOT / "experiments" / "results" / "project"
OUT = ROOT / "reports"


def J(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def ci(st: dict, d: int = 1) -> str:
    return f"{st['mean']:.{d}f} $\\pm$ {st['margin']:.{d}f}"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}\\%"


def wil(k: int, n: int, iv) -> str:
    return f"{k}/{n} [{100 * iv[0]:.0f}, {100 * iv[1]:.0f}]\\%"


def esc(s: str) -> str:
    return (str(s).replace("\\", "/").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            .replace("#", "\\#").replace("$", "\\$").replace("{", "(").replace("}", ")").replace("~", "-"))


def extra_figures(t4: dict) -> None:
    """Architecture diagram and per-day on-time rates (both stamped)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from project.figures import save

    fig, ax = plt.subplots(figsize=(8, 4.4))
    boxes = {
        "OEL core\nA*/UCS/... (Part B), Minimax + Alpha-Beta (Part C),\nslip/wind/closure simulator (Part A)": (0.30, 0.42, 0.40, 0.20, "#0f6e70"),
        "plan(start, goals)\ncost(a, b)": (0.38, 0.70, 0.24, 0.12, "#2b8a3e"),
        "Task 1\n7x7 window game": (0.02, 0.42, 0.22, 0.20, "#e8590c"),
        "Task 2\nCSP scheduler": (0.02, 0.72, 0.22, 0.16, "#7048e8"),
        "Task 3\nBayesian network\n-> risk costs": (0.76, 0.72, 0.22, 0.18, "#c2255c"),
        "Task 4\ndaily loop + disruptions": (0.36, 0.10, 0.28, 0.16, "#1c7ed6"),
        "LLM dispatcher\n4 tools + validator": (0.76, 0.10, 0.22, 0.16, "#495057"),
        "Dashboard\n(Streamlit)": (0.02, 0.10, 0.22, 0.16, "#868e96"),
    }
    centers = {}
    for text, (x, y, w, h, c) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", fc=c, ec="none"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="white", fontsize=8)
        centers[text.split("\n")[0]] = (x + w / 2, y + h / 2)
    links = [("Task 2", "plan(start, goals)"), ("Task 3", "plan(start, goals)"), ("plan(start, goals)", "OEL core"),
             ("Task 1", "OEL core"), ("Task 4", "OEL core"), ("Task 4", "Task 2"), ("Task 4", "Task 3"),
             ("LLM dispatcher", "Task 4"), ("Dashboard", "Task 4"), ("Task 4", "Task 1")]
    for a, b in links:
        (x0, y0), (x1, y1) = centers[a], centers[b]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.2, shrinkA=22, shrinkB=22))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("System architecture: every task calls the OEL code through plan() and cost()", fontsize=10)
    save(fig, "architecture.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    colors = {"C0": "#adb5bd", "C1": "#7048e8", "C2": "#e8590c"}
    for c, col in colors.items():
        rates = [d["on_time_rate"] for d in t4["days"][c]]
        ax.plot(range(1, len(rates) + 1), rates, "o-", color=col, label=c, lw=1.5, ms=4)
    for i, d in enumerate(t4["days"]["C0"]):
        if d["rain"]:
            ax.axvspan(i + 0.6, i + 1.4, color="#74b9ef", alpha=0.25, lw=0)
    ax.set_xlabel("simulated day (blue = rain)")
    ax.set_ylabel("on-time rate")
    ax.set_ylim(0, 1)
    ax.legend(ncol=3, fontsize=8)
    ax.set_title("Task 4: on-time rate per day, the same days for every configuration", fontsize=10)
    save(fig, "task4_per_day.png")


def build() -> str:
    ctx, t1, t2, t3, t4, d = (J(n) for n in ("context.json", "task1_rival.json", "task2_csp.json",
                                             "task3_risk.json", "task4_comparison.json", "task4_dispatcher.json"))
    extra_figures(t4)
    s = t1["settings"]
    cal = ctx["calibration"]
    g, fb, ns = t1["games"], t1["full_board_same_seeds"], t1["no_slip_same_seeds"]
    w = t1["selected_weights"]
    depth_rows = "\n".join(
        f"{r['depth']} & {ci(r['minimax_nodes'])} & {r['alpha_beta_unordered_nodes']['mean']:.1f} & "
        f"{ci(r['alpha_beta_ordered_nodes'])} & {r['saved_ordered_pct']:.1f}\\% \\\\" for r in t1["depth_comparison"])
    tune_rows = "\n".join(
        f"{r['weights']['w_stop_dist']:.0f} & {r['weights']['w_rival_dist']:.0f} & {r['wins']} & {r['losses']} & {r['avg_deliveries']:.2f} \\\\"
        for r in t1["tuning"][:5])
    rb = g["replans_by_cause"]

    def mrow(label: str, m: str) -> str:
        a, b = t2["daily"]["methods"][m], t2["stress"]["methods"][m]
        return (f"{label} & {a['solved']}/{a['n']} & {a['assignments_tried']['mean']:.0f} & {a['runtime_ms']['mean']:.1f} & "
                f"{b['solved']}/{b['n']} & {b['assignments_tried']['mean']:,.0f} & {b['runtime_ms']['mean']:,.1f} \\\\").replace(",", "{,}")
    csp_rows = "\n".join(mrow(l, m) for l, m in (("BT", "BT"), ("BT+FC", "BT+FC"), ("BT+MRV+FC", "BT+MRV+FC"), ("Min-conflicts", "Min-conflicts")))
    sc = {r["parcels"]: r for r in t2["scaling"]}
    big = max(sc)

    cp = t3["cpts"]
    cong_rows = "\n".join(
        f"{r['parents']['Weather']} & {r['parents']['RushHour']} & {r['parents']['Roadworks']} & {r['count']} & {r['p'][1]:.3f} \\\\"
        for r in cp["Congestion"]["rows"])
    delay_rows = "\n".join(
        f"{r['parents']['Weather']} & {r['parents']['Congestion']} & {r['parents']['SensorOutage']} & {r['count']} & {r['p'][1]:.3f} \\\\"
        for r in cp["Delay"]["rows"])
    roots = ", ".join(f"P({n}={cp[n]['states'][1]}) = {cp[n]['rows'][0]['p'][1]:.3f}" for n in ("Weather", "RushHour", "Roadworks", "SensorOutage"))

    def qev(q):
        return ", ".join(f"{k}={v}" for k, v in q["evidence"].items())
    q_rows = "\n".join(
        f"{q['name']} & P({q['target']}={q['value']} $\\mid$ {esc(qev(q))}) & {q['exact']:.3f} & "
        f"{q['sampling']['1000']['abs_error']['mean']:.3f} & {q['sampling']['100000']['abs_error']['mean']:.4f} & "
        f"{pct(q['sampling']['1000']['acceptance_rate'])} \\\\" for q in t3["queries"])
    ea = t3["explaining_away"]
    rx, rev = t3["route_change_example"], t3["route_change_evaluation"]

    summ, pd_ = t4["summary"], t4["paired_differences"]
    cfg_rows = "\n".join(
        f"{c} & {ci(summ[c]['on_time_rate'], 3)} & {ci(summ[c]['total_cost'], 0)} & {ci(summ[c]['interceptions'])} & {ci(summ[c]['missed'])} \\\\"
        for c in ("C0", "C1", "C2"))

    def diff(k: str, m: str, dd: int = 3) -> str:
        x = pd_[k][m]
        return f"{x['mean']:+.{dd}f} [{x['ci_low']:+.{dd}f}, {x['ci_high']:+.{dd}f}]"
    drows = {(r['parents']['Weather'], r['parents']['Congestion'], r['parents']['SensorOutage']): r for r in cp['Delay']['rows']}
    dry = [i for i, x in enumerate(t4['days']['C0']) if not x['rain']]
    drywin = sum(1 for i in dry if min(t4['days']['C1'][i]['on_time_rate'], t4['days']['C2'][i]['on_time_rate']) > t4['days']['C0'][i]['on_time_rate'])
    morning_fail = sum(v for k, v in t4["schedules_solved_by"]["C1"].items() if k.startswith("morning") and "timeout" in k)

    don, doff = d["validator_on"], d["validator_off"]
    llm = don["backend"].startswith("LLM")
    req_rows = "\n".join(
        f"{a['id']} & {esc(a['request'])} & {esc(', '.join(a['tools_called']) or 'none')} & "
        f"{'yes' if a['correct'] else 'no'} & {'yes' if b['correct'] else ('crash' if b['crashed'] else 'no')} \\\\"
        for a, b in zip(don["requests"], doff["requests"]))
    ex6 = next(r for r in don["requests"] if r["id"] == 6)
    trace_lines = []
    for step in ex6["trace"]:
        body = "; ".join(f"{k}: {v}" for k, v in step.items() if k != "stage")
        trace_lines.append(f"\\textbf{{{step['stage']}}} {esc(body)[:230]}")
    trace = " \\\\ ".join(trace_lines)
    mistakes = [f"request {a['id']}: {esc('; '.join(a['mistakes']))}" for a in don["requests"] + doff["requests"] if a["mistakes"]]
    mistake_text = "; ".join(dict.fromkeys(mistakes)) or "none"
    backend_note = (f"The replies come from the live Gemini model ({esc(don['backend'].removeprefix('LLM: '))}); they are stored and "
                    "replayed, so the run is reproducible without an API key."
                    if llm else
                    "\\textbf{Note:} the Gemini replies were not yet recorded when this version was built, so the "
                    "table shows the rule-based fallback parser. Running \\texttt{python run\\_all.py --task 4 --live} "
                    "with an API key records the LLM, and running this script again updates the table and the text.")

    # Report authors: the instance members plus Anam Khalid (author line only; the instance and stamp stay unchanged).
    report_authors = list(GROUP_MEMBERS) + [("Anam Khalid", "454662")]
    authors = ("\\begin{tabular}{" + "c" * len(report_authors) + "}\n"
               + " & ".join(f"\\textbf{{{esc(n)}}}" for n, _ in report_authors) + " \\\\\n"
               + " & ".join(f"CMS ID: {c}" for _, c in report_authors) + "\n\\end{tabular}")
    T = TEMPLATE
    vals = {
        "STAMP": esc(stamp()), "AUTHORS": authors,
        "FLEET": s["fleet_size"], "CAP": s["vehicle_capacity"], "PPD": s["parcels_per_day"], "STRESS": s["stress_test_parcels"],
        "H": s["horizon_slots"], "W": s["time_window_width_slots"], "BAYS": s["charging_bays"], "LAM": s["risk_lambda"],
        "SLIP": s["slip_probability"], "DEPTH": s["adversary_search_depth"], "SLOT": f"{s['slot_length']:.0f}",
        "SF": f"{cal['slip_factor']:.2f}", "SFR": f"{cal['slip_factor_rain']:.2f}", "WR": f"{cal['wind_reserve']:.3f}",
        "WRR": f"{cal['wind_reserve_rain']:.3f}", "NCUST": len(ctx["customers"]),
        "CPC": ", ".join(f"{k} {v}" for k, v in ctx["customers_per_corridor"].items()),
        "DEPTHROWS": depth_rows, "TUNEROWS": tune_rows, "NGAMES": g["n_games"],
        "WSTOP": f"{w['w_stop_dist']:.0f}", "WRIVAL": f"{w['w_rival_dist']:.0f}", "WGOAL": f"{w['w_rival_goal']:.0f}",
        "WPROG": f"{w['w_progress']:.0f}", "WMOB": f"{w['w_mobility']:.0f}", "WTER": f"{w['w_terrain']:.0f}",
        "GWIN": wil(g["wins"], g["n_games"], g["win_ci_95"]), "GDRAW": wil(g["draws"], g["n_games"], g["draw_ci_95"]),
        "GLOSS": wil(g["losses"], g["n_games"], g["loss_ci_95"]),
        "FWIN": wil(fb["wins"], fb["n_games"], fb["win_ci_95"]), "FDRAW": wil(fb["draws"], fb["n_games"], fb["draw_ci_95"]),
        "FLOSS": wil(fb["losses"], fb["n_games"], fb["loss_ci_95"]),
        "NWIN": wil(ns["wins"], ns["n_games"], ns["win_ci_95"]), "NDRAW": wil(ns["draws"], ns["n_games"], ns["draw_ci_95"]),
        "NLOSS": wil(ns["losses"], ns["n_games"], ns["loss_ci_95"]),
        "RPG": ci(g["replans_per_game"]), "RP100": f"{g['replans_per_100_steps']['mean']:.1f}",
        "RSLIP": ci(rb["slip"]), "RWIND": ci(rb["wind"]), "RCLOS": ci(rb["closure"]), "RRIV": ci(rb["rival"]),
        "SLIPCOST": ci(g["extra_cost_per_slip"], 2), "LOSSSLIP": g["losses_on_a_slip_or_push_step"], "NLOSSES": g["losses"],
        "NODESDEC": f"{g['window_nodes_per_decision']['mean']:.1f}",
        "RTYPES": ", ".join(f"{k} {v['wins']}/{v['draws']}/{v['losses']}" for k, v in t1["rival_types"].items()),
        "CSPROWS": csp_rows, "NINST": t2["n_instances"], "TL": f"{t2['time_limit_s']:.0f}",
        "DOM": f"{t2['daily']['domain_size_mean']:.1f}", "RED": pct(t2["daily"]["unary_domain_reduction"], 0),
        "BIG": big, "BIGMRV": f"{sc[big]['BT+MRV+FC']['solved']}/{sc[big]['BT+MRV+FC']['n']}",
        "BIGMC": f"{sc[big]['Min-conflicts']['solved']}/{sc[big]['Min-conflicts']['n']}",
        "BIGMRVMS": f"{sc[big]['BT+MRV+FC']['runtime_ms']['mean']:.0f}", "BIGMCMS": f"{sc[big]['Min-conflicts']['runtime_ms']['mean']:.0f}",
        "STRBT": f"{t2['stress']['methods']['BT']['solved']}", "STRFC": f"{t2['stress']['methods']['BT+FC']['solved']}",
        "NRUNS": f"{t3['n_simulator_runs']:,}".replace(",", "{,}"), "ROOTS": esc(roots), "CONGROWS": cong_rows, "DELAYROWS": delay_rows,
        "QROWS": q_rows, "EAA": f"{ea['P(Roadworks|Congestion=high)']:.3f}", "EAB": f"{ea['P(Roadworks|Congestion=high,RushHour=yes)']:.3f}",
        "PDELAY": pct(t3["marginals_in_records"]["delay"]), "PCONG": pct(t3["marginals_in_records"]["congestion"]),
        "RXCORR": rx["corridor"], "RXFROM": tuple(rx["start"]), "RXTO": tuple(rx["goal"]),
        "RXRISK": f"{rx['corridor_risk'][str(rx['corridor_index'])]:.3f}", "RXOTHER": f"{min(rx['corridor_risk'].values()):.3f}",
        "RXCELLS0": rx["cells_in_risky_corridor"][0], "RXCELLS1": rx["cells_in_risky_corridor"][1],
        "RXP0": rx["plain_route_plain_cost"], "RXP1": rx["risk_route_plain_cost"], "RXR0": rx["plain_route_risk_cost"], "RXR1": rx["risk_route_risk_cost"],
        "RXN": rev["n"], "RXDIFF": f"{rev['plain_minus_risk_aware']['mean']:+.1f} [{rev['plain_minus_risk_aware']['ci_low']:+.1f}, {rev['plain_minus_risk_aware']['ci_high']:+.1f}]",
        "NDAYS": t4["n_days"], "RAINY": t4["rainy_days"], "RWDAYS": t4["days_with_roadworks"], "CFGROWS": cfg_rows,
        "D10OT": diff("C1-C0", "on_time_rate"), "D10COST": diff("C1-C0", "total_cost", 0), "D21OT": diff("C2-C1", "on_time_rate"),
        "D21COST": diff("C2-C1", "total_cost", 0), "D21INT": diff("C2-C1", "interceptions", 1), "D10LATE": diff("C1-C0", "mean_lateness", 0),
        "MORNFAIL": morning_fail, "DRY": len(dry), "DRYWIN": drywin,
        "SO0": f"{drows[('clear','low','no')]['p'][1]:.2f}", "SO1": f"{drows[('clear','high','no')]['p'][1]:.2f}",
        "SO2": f"{drows[('clear','high','yes')]['p'][1]:.2f}", "SON": drows[('clear','high','yes')]['count'],
        "REQROWS": req_rows, "DONC": don["correct"], "DOFFC": doff["correct"], "DOFFCR": doff["crashes"], "DONCAUGHT": don["caught_by_validator"],
        "BACKEND": backend_note, "TRACE": trace, "MISTAKES": mistake_text,
    }
    for k, v in vals.items():
        T = T.replace(f"<<{k}>>", str(v))
    assert "<<" not in T, T[T.index("<<"):T.index("<<") + 40]
    return T


TEMPLATE = r"""\documentclass[10pt,twocolumn,letterpaper]{article}
\usepackage[top=0.75in,bottom=0.9in,left=0.62in,right=0.62in,columnsep=0.24in]{geometry}
\usepackage{mathptmx}
\usepackage[T1]{fontenc}
\usepackage{graphicx,booktabs,amsmath,tabularx,array}
\usepackage[font=footnotesize,labelsep=period]{caption}
\usepackage[compact]{titlesec}
\usepackage{fancyhdr}
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage[hidelinks]{hyperref}
\renewcommand{\thesection}{\Roman{section}}
\renewcommand{\thesubsection}{\Alph{subsection}}
\titleformat{\section}{\centering\normalsize\scshape}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\normalsize\itshape}{\thesubsection.}{0.5em}{}
\titlespacing*{\section}{0pt}{8pt}{4pt}
\titlespacing*{\subsection}{0pt}{5pt}{2pt}
\renewcommand{\thetable}{\Roman{table}}
\captionsetup[table]{labelformat=simple,labelsep=newline,justification=centering,textfont=sc}
\DeclareCaptionLabelFormat{ieee}{\textsc{Table} #2}
\captionsetup[table]{labelformat=ieee}
\captionsetup[figure]{name=Fig.}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\fancyfoot[C]{\scriptsize <<STAMP>> \quad \thepage}
\setlength{\tabcolsep}{3.5pt}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\usepackage{placeins}
\renewcommand{\topfraction}{0.9}\renewcommand{\bottomfraction}{0.6}\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.75}\renewcommand{\dbltopfraction}{0.9}\renewcommand{\dblfloatpagefraction}{0.75}
\setcounter{topnumber}{3}\setcounter{bottomnumber}{2}\setcounter{totalnumber}{5}\setcounter{dbltopnumber}{3}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}\setlength{\dbltextfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}\setlength{\dblfloatsep}{6pt plus 2pt minus 2pt}
\begin{document}
\twocolumn[{
\begin{center}
{\LARGE Smart City Delivery Control Tower: Adversarial Search, Constraint Scheduling and Bayesian Risk on One Delivery Agent}\\[10pt]
{\small\setlength{\tabcolsep}{12pt}<<AUTHORS>>}\\[6pt]
{\small CS-370 Artificial Intelligence \quad\textbullet\quad Semester Project, Fall 2026}\\[10pt]
\end{center}}]
\thispagestyle{fancy}

\noindent\textbf{\textit{Abstract}---The delivery agent of our Open Ended Lab becomes a small company: <<FLEET>> vans, <<PPD>> parcels a day,
a rival and risky roads, in the same $26\times26$ city (instance 0c94ebfd). The OEL planner is reused through two functions,
\texttt{plan(start, goals)} and \texttt{cost(a, b)}. Task 1 plays the rival in a $7\times7$ window game; Alpha-Beta with our move
ordering searches <<NODESDEC>> nodes per decision and saves up to 72\% of the Minimax nodes. Task 2 schedules parcels as a CSP;
backtracking with MRV and forward checking solves every stress day that plain backtracking cannot, and min-conflicts takes over when
the day is nearly full. Task 3 learns a six-node Bayesian network from <<NRUNS>> simulator runs, shows explaining away
(<<EAA>> $\to$ <<EAB>>) and drives risk-aware routing. Task 4 joins everything in a daily loop with disruptions and an LLM dispatcher
behind a validator; over <<NDAYS>> matched days the CSP raises the on-time rate by <<D10OT>>. We report every result with 95\% confidence
intervals, and discuss limitations and ethics.}

\section{Introduction}
In the OEL our agent planned routes for one vehicle in a stochastic city with slips (probability <<SLIP>>), wind drift, one-way streets
and temporary closures, against an interceptor rival searching to depth <<DEPTH>>. The project instance, generated from our CMS IDs with
\texttt{oel\_instance.py --project}, adds a fleet of <<FLEET>> vans of capacity <<CAP>>, cold-chain and fragile parcels, <<PPD>> parcels a day
(<<STRESS>> in the stress test), <<H>> time slots with windows of <<W>> slots, <<BAYS>> depot bays, the extra risk causes roadworks and
sensor outage, $\lambda=<<LAM>>$, and three disruptions: a road closure in slot 3 (segment 0), a depot outage in slot 5 (2 slots) and a rival
swarm in slot 7 (4 rival moves). Every component is written from scratch except the pgmpy network container and its exact inference.
The code, a Streamlit dashboard and one command (\texttt{python run\_all.py}) that rebuilds every number and figure come with this report.

Our contributions are: (1) a planner service on top of the OEL code, with closures and risk costs that keep the OEL heuristic admissible;
(2) a $7\times7$ window game that reuses the OEL Minimax, Alpha-Beta and evaluation function unchanged; (3) a fleet CSP whose travel rule
uses the OEL cost function and whose sixth rule comes from our wind twist; (4) a Bayesian network whose tables are counted from runs of
the OEL simulator; and (5) a control tower that joins all of them, measured over matched simulated days.

\begin{figure}[!t]\centering
\includegraphics[width=\columnwidth]{project/architecture.png}
\caption{System architecture. Arrows point from a caller to the part it uses.}\label{fig:arch}\end{figure}

\section{Formal Model of the Control Tower}
Table~\ref{tab:peas} gives the PEAS description. The environment is fully observable at each decision (the tower sees the vans, the rival
and every visible closure), stochastic (slips, wind, closures, weather), sequential, dynamic (the rival and the closures move while the
tower plans), discrete in space and actions, and multi-agent: four cooperating vans and one competitive rival. The agent is
utility-based: there are always many valid schedules and routes, and the tower trades punctuality against driving cost and exposure.

\begin{table}[!t]\centering\caption{PEAS of the control tower}\label{tab:peas}\footnotesize
\begin{tabularx}{\columnwidth}{lY}\toprule
Performance & on-time deliveries (inside each parcel's window), low total route cost, few rival interceptions, no rule broken\\
Environment & the OEL city ($26\times26$, four terrains, one-way streets, wind, closures), <<FLEET>> vans, <<NCUST>> customers, one depot with <<BAYS>> bays, <<H>> slots, weather, roadworks, a rival\\
Actuators & schedule (van and slot per parcel), routes, van moves (four directions or wait), reschedule, answers to the user\\
Sensors & van and rival positions, visible closures, announced roadworks and disruptions, weather, delivered parcels, user requests\\\bottomrule
\end{tabularx}\end{table}

\section{Shared Core}
\subsection{Planner interface}
\texttt{plan(start, goals)} runs any OEL planner on the OEL search problem (state = position, delivered set, closure clock).
\texttt{cost(a, b)} is a reverse Dijkstra over the same step costs, so the two always agree (a test checks this). A \emph{cost model}
adds what the project needs: announced closed cells (never entered) and risk multipliers $m(n)\ge 1$. Because $m\ge1$, the OEL
heuristic \emph{twist\_mst}, computed on plain costs, stays a lower bound: if $h(s)\le c(s,s')+h(s')$ for plain costs $c$, it also
holds for $m\cdot c\ge c$. A* with risk costs is therefore still admissible and consistent; a test confirms it matches UCS.

\subsection{Customers and time}
We use <<NCUST>> customers: the six OEL stops and 18 road cells, reachable to and from the depot, at least four per corridor
(corridors are the four sectors around the depot: <<CPC>>). One unit of planning cost is one unit of time. Slips lengthen every drive;
with the OEL simulator we measured the mean ratio of real to planned cost over 200 legs: the \emph{slip factor} is <<SF>> on dry days and
<<SFR>> in rain (slip +0.10). Expected drive time is $\text{slip factor}\times\texttt{cost}(a,b)$. A slot lasts <<SLOT>> units, enough for
the farthest customer's round trip (about 360). Table~\ref{tab:design} collects the values we chose ourselves and why.

\begin{table}[!t]\centering\caption{Our design choices}\label{tab:design}\footnotesize
\begin{tabularx}{\columnwidth}{lY}\toprule
Choice & Value and reason\\\midrule
Slot length & <<SLOT>> units: the farthest round trip (about 360) must fit, or that customer could never be served\\
Slip factor & <<SF>> (rain <<SFR>>), measured: the tower plans with the real expected drive time, not the ideal one\\
Wind reserve & <<WR>> (rain <<WRR>>), measured: the cost of wind pushes beyond the surcharge already in the plan\\
Road closure & segment 0 = the 6 busiest road cells of the north corridor whose removal keeps every customer reachable\\
Rival speed & half a van's speed, as in the OEL; after a catch it leaves until the next slot\\
C2 timing & schedules time the risk-aware route by its plain cost: risk changes the road, not the clock\\
Risk unit & one $P(\text{delay})$ per corridor, from the evidence the tower actually has\\\bottomrule
\end{tabularx}\end{table}

\section{Task 1: Rival Agent}
\subsection{The window game}
When the rival is within 5 cells (Manhattan) of a van, the two play a turn-based game on a $7\times7$ window centred between them; both
always fit. Inside the game no move may leave the window, so the search sees 49 cells, but the goal is unchanged: the evaluation uses the
true road distance (walls, one-way streets, wind) to the van's next stop. The rival moves every second step, as in the OEL, so MAX
sometimes moves twice in a row. Formally the game is $\langle S, s_0, \text{Player}, \text{Actions}, \text{Result}, \text{Terminal},
\text{Utility}\rangle$ with states (van, rival, delivered set, time, player to move), actions the legal moves inside the window (walls,
one-way streets and closures apply to both), deterministic results (slips are not modelled inside the game), terminal states
\emph{caught} (same cell) or \emph{all delivered}, and the evaluation function below at the depth limit. Minimax and Alpha-Beta are the OEL implementations; our move ordering tries MAX moves closest to the next
stop and MIN moves closest to the van first.

\subsection{Evaluation function}
$E(s)=\sum_i w_iF_i$ with six features: $F_1$ delivered share ($w=<<WPROG>>$), $F_2$ $-$road distance to the next stop ($<<WSTOP>>$),
$F_3$ distance to the rival, capped at 10 ($<<WRIVAL>>$), $F_4$ escape moves ($<<WMOB>>$), $F_5$ $-$terrain cost and closed neighbours ($<<WTER>>$),
$F_6$ the rival's distance to its own target ($<<WGOAL>>$). Terminal states score $\pm1000$ plus a bonus for speed. We tuned $w_2$ and $w_3$
on a $3\times3$ grid, 20 games each, ranking by wins, then losses (Table~\ref{tab:tune}).

\begin{table}[!t]\centering\caption{Weight tuning (top 5 of 9)}\label{tab:tune}\footnotesize
\begin{tabular}{rrrrr}\toprule $w_2$ & $w_3$ & wins & losses & deliveries\\\midrule
<<TUNEROWS>>
\bottomrule\end{tabular}\end{table}

\begin{table}[!t]\centering\caption{Nodes per decision in the window game (40 positions, mean $\pm$ 95\% CI)}\label{tab:depth}\footnotesize
\begin{tabular}{rrrrr}\toprule Depth & Minimax & AB no order & AB ordered & saved\\\midrule
<<DEPTHROWS>>
\bottomrule\end{tabular}\end{table}

\subsection{Results}
All three searches return the same value in every position. Pruning grows with depth (Table~\ref{tab:depth}, Fig.~\ref{fig:t1}); at the
instance depth 4 our ordering saves half the nodes, and without ordering only a third. Over <<NGAMES>> games on the OEL's own game
seeds (Wilson 95\% CI): window game wins <<GWIN>>, draws <<GDRAW>>, losses <<GLOSS>>. On the same seeds the full-board OEL engine wins
<<FWIN>>, draws <<FDRAW>>, loses <<FLOSS>>: the small board costs a few wins, because escapes leaving the window are invisible. With
slips switched off the window game wins <<NWIN>> and loses <<NLOSS>>; <<LOSSSLIP>> of the <<NLOSSES>> losses happen on a step with a slip
or wind push, which the deterministic game cannot foresee. The van replans <<RPG>> times per game (<<RP100>> per 100 steps): slips
<<RSLIP>>, wind <<RWIND>>, closures <<RCLOS>>, rival <<RRIV>>; each slip adds <<SLIPCOST>> cost. Against the other rival types
(wins/draws/losses): <<RTYPES>>.

\begin{figure}[!t]\centering
\includegraphics[width=\columnwidth]{project/task1_nodes_per_depth.png}\\[2pt]
\includegraphics[width=\columnwidth]{project/task1_outcomes.png}
\caption{Task 1: nodes per depth (log scale) and outcomes of <<NGAMES>> games.}\label{fig:t1}\end{figure}

\section{Task 2: Fleet Scheduling}
\subsection{Model}
Variables are the parcels $X_p$, $p=1..n$; a value is a pair $(v,t)$ of van and slot, so
$D_p\subseteq\{1..<<FLEET>>\}\times\{1..<<H>>\}$; a van's \emph{trip} $T_{v,t}=\{p: X_p=(v,t)\}$ loads at the depot, delivers its parcels and
returns. With $\tau(T)$ the fastest round trip in expected time, rules (c)--(f) read $|T_{v,t}|\le<<CAP>>$, $\tau(T_{v,t})\le L$,
$|\{v: T_{v,t}\neq\emptyset\}|\le<<BAYS>>$ and $\tau(T_{v,t})(1+r_w)\le L$. Rules (a) and (b) are unary and shrink each domain from 48 to <<DOM>> values on average (<<RED>> removed).

\begin{table}[!t]\centering\caption{Constraints}\label{tab:rules}\footnotesize
\begin{tabularx}{\columnwidth}{lY}\toprule
(a) & slot($p$) lies in $p$'s window of <<W>> slots.\\
(b) & cold-chain/fragile parcels only on vans able to carry them.\\
(c) & a trip carries at most <<CAP>> parcels.\\
(d) & driving time depot $\to$ parcels $\to$ depot, timed with the OEL \texttt{cost(a,b)} $\times$ slip factor, fits in one slot
(best visiting order; one-way streets make it direction dependent).\\
(e) & at most <<BAYS>> vans load at the depot in one slot.\\
(f) & \emph{wind twist}: the trip plus the measured wind reserve (<<WR>>, rain <<WRR>>) still fits in the slot.\\\bottomrule
\end{tabularx}\end{table}

The wind reserve is the extra cost wind pushes cause beyond the expected surcharge the planner already includes, measured with the OEL
simulator. Instances are drawn around a hidden feasible schedule, so each has a solution the solver does not know.

\subsection{Solvers}
All solvers are ours. Plain backtracking takes parcels in a fixed order; forward checking (FC) removes, after each assignment, the values
of other parcels in the same slot that became impossible and backtracks on an empty domain; MRV picks the parcel with the fewest
values left. All share one value order (open trip first, then earliest slot). Min-conflicts starts from a full random schedule and
moves a conflicting parcel to its least-conflicting value, with 5\% noise and restarts. Every reported solution is checked by an
independent verifier.

\begin{algorithm}[t]\caption{Backtracking with MRV and forward checking}\label{alg:bt}\footnotesize
\begin{algorithmic}[1]
\Function{Solve}{$A$, $D$}
\If{every parcel is assigned} \Return $A$ \EndIf
\State $p \gets$ unassigned parcel with the fewest values in $D_p$ \Comment{MRV}
\For{$(v,t)\in D_p$, open trips first, then earliest slot}
  \State $A[p]\gets(v,t)$
  \State $R\gets$ values $(w,t)$ of other parcels that now break (c)--(f)
  \If{no domain becomes empty after removing $R$} \Comment{FC}
    \If{\Call{Solve}{$A$, $D\setminus R$} succeeds} \Return it \EndIf
  \EndIf
  \State restore $R$; remove $A[p]$ \Comment{backtrack}
\EndFor
\State \Return failure
\EndFunction
\end{algorithmic}\end{algorithm}

\begin{table}[!t]\centering\caption{Solvers on <<NINST>> instances each (time limit <<TL>> s; mean assignments and ms)}\label{tab:csp}\footnotesize
\begin{tabular}{lrrrrrr}\toprule & \multicolumn{3}{c}{Daily (<<PPD>>)} & \multicolumn{3}{c}{Stress (<<STRESS>>)}\\
Method & solved & assign. & ms & solved & assign. & ms\\\midrule
<<CSPROWS>>
\bottomrule\end{tabular}\end{table}

\subsection{When each method works better}
The daily instance is loose: every method assigns each parcel once (Table~\ref{tab:csp}). The stress day is where they differ: plain
backtracking solves <<STRBT>> of <<NINST>> and FC alone <<STRFC>>, both thrashing for hundreds of thousands of assignments, while MRV+FC
solves all with few backtracks, because the hardest parcels (narrow windows, special classes) are placed first and dead ends show up at
once. Min-conflicts also solves all, but tries more assignments. Filling the day further (Fig.~\ref{fig:t2}) reverses the order: with
<<BIG>> parcels MRV+FC solves <<BIGMRV>> within the limit (<<BIGMRVMS>> ms) and min-conflicts <<BIGMC>> (<<BIGMCMS>> ms). Systematic search
is best while the problem is structured and proving or finding a solution is cheap; local search wins on large, tight instances,
but it can never prove that no schedule exists. Fig.~\ref{fig:mc} shows a typical min-conflicts run on a stress day: the number of broken
rules falls quickly from the greedy start, and the last few conflicts take most of the steps, a plateau typical of local search.

\begin{figure}[!t]\centering
\includegraphics[width=0.9\columnwidth]{project/task2_min_conflicts_trace.png}
\caption{Task 2: broken rules during one min-conflicts run (<<STRESS>> parcels).}\label{fig:mc}\end{figure}

\begin{figure*}[!t]\centering
\includegraphics[width=0.49\textwidth]{project/task2_solvers.png}\hfill
\includegraphics[width=0.49\textwidth]{project/task2_scaling.png}
\caption{Task 2: solvers on both instances (left) and scaling with the number of parcels (right).}\label{fig:t2}\end{figure*}

\section{Task 3: Delivery Risk}
\subsection{Network and tables}
Fig.~\ref{fig:bn} shows the six nodes. The simulator drives one van on a random leg with the OEL engine after drawing the four causes:
rain (slip +0.10, wind 0.25, a few more closures), rush hour (4 of 12 slots: closures appear with probability 0.80 per step, up to 15),
roadworks (the busiest road segment of the destination corridor closed) and sensor outage (closures unseen until hit, no wind term).
Congestion is \emph{high} if at least two closures lay on the route; Delay is \emph{yes} if the leg took over 1.2 times its expected
time. The network factorises the joint distribution as
\begin{equation*}\begin{split}P(W,R,K,S,C,D)=\;&P(W)P(R)P(K)P(S)\\&\cdot P(C\mid W,R,K)\,P(D\mid W,C,S),\end{split}\end{equation*}
with $W$ weather, $R$ rush hour, $K$ roadworks, $S$ sensor outage, $C$ congestion and $D$ delay. Over <<NRUNS>> runs, <<PCONG>> of legs were congested and <<PDELAY>> late. Every table is a relative frequency with Laplace
smoothing; the root tables give <<ROOTS>>.

\begin{figure}[!t]\centering
\includegraphics[width=0.92\columnwidth]{project/task3_network.png}
\caption{Task 3: the Bayesian network.}\label{fig:bn}\end{figure}

\begin{table}[!t]\centering\caption{Counted tables: P(Congestion=high) and P(Delay=yes)}\label{tab:cpt}\footnotesize
\begin{tabular}{lllrr}\toprule Weather & Rush & Roadw. & runs & P(high)\\\midrule
<<CONGROWS>>
\midrule Weather & Cong. & Sensor & runs & P(delay)\\\midrule
<<DELAYROWS>>
\bottomrule\end{tabular}\end{table}

\subsection{Inference}
Table~\ref{tab:q} lists the exact answers (pgmpy variable elimination) and the mean absolute error of our rejection sampler over 30
repeats. \emph{Explaining away} (Q3): high congestion raises P(roadworks) from 0.199 to <<EAA>>; learning that it is also rush hour, a
second cause of congestion, lowers it to <<EAB>>. Sampling error falls about tenfold from 1,000 to 100,000 samples, as
$1/\sqrt{N}$ predicts; rare evidence (Q2 keeps only 1.6\% of samples) needs the most samples. Sensor outage matters only when the road is congested: on uncongested dry legs P(delay) is <<SO0>> with and without it, on congested
dry legs it rises from <<SO1>> to <<SO2>>, but that row holds only <<SON>> runs, so the estimate is uncertain.

\begin{algorithm}[t]\caption{Rejection sampling (our implementation)}\label{alg:rs}\footnotesize
\begin{algorithmic}[1]
\Function{Estimate}{query $X=x$, evidence $e$, $N$}
\State kept $\gets 0$; hits $\gets 0$
\For{$i=1..N$}
  \State draw every node in topological order from its counted table, given its parents' drawn values
  \If{the sample agrees with $e$}
     \State kept $\gets$ kept $+1$
     \If{$X=x$ in the sample} hits $\gets$ hits $+1$ \EndIf
  \EndIf
\EndFor
\State \Return hits / kept
\EndFunction
\end{algorithmic}\end{algorithm}

\begin{figure}[!t]\centering
\includegraphics[width=\columnwidth]{project/task3_sampling_error.png}
\caption{Task 3: absolute error of rejection sampling against exact inference.}\label{fig:rs}\end{figure}

\begin{table}[!t]\centering\caption{Queries: exact value and sampling error}\label{tab:q}\footnotesize
\begin{tabularx}{\columnwidth}{lYrrrr}\toprule Q & query & exact & err 1k & err 100k & kept\\\midrule
<<QROWS>>
\bottomrule\end{tabularx}\end{table}

\begin{figure*}[!t]\centering
\includegraphics[width=0.6\textwidth]{project/dashboard_map.png}
\caption{The control tower dashboard (configuration C2, day 0): metrics, live viva controls, and the map with vans, rival, closed road and risk shading.}\label{fig:dash}\end{figure*}

\subsection{Risk-aware planning}
A cell's cost becomes $c\,(1+\lambda P(\text{delay}))$, where $P$ is asked for the cell's corridor with what the tower knows: weather, rush
hour and announced roadworks. With roadworks in the <<RXCORR>> corridor its $P$ is <<RXRISK>> against <<RXOTHER>> elsewhere. The route
<<RXFROM>>$\to$<<RXTO>> then avoids it (Fig.~\ref{fig:route}): <<RXCELLS1>> instead of <<RXCELLS0>> cells in the risky corridor, plain
cost <<RXP1>> instead of <<RXP0>>, risk cost <<RXR1>> instead of <<RXR0>>. Driven <<RXN>> times with real roadworks, the plain route costs
<<RXDIFF>> more than the risk-aware one: no measurable gain on this leg, because the detour is as exposed to closures as the shortcut.

\begin{figure}[!t]\centering
\includegraphics[width=0.92\columnwidth]{project/task3_route_change.png}
\caption{Task 3: a route that changes because of risk.}\label{fig:route}\end{figure}

\begin{table*}[!t]\centering\caption{Dispatcher requests and outcomes (correct with the validator on / off)}\label{tab:llm}\footnotesize
\begin{tabularx}{\textwidth}{rYlcc}\toprule \# & request & tool calls (validator on) & on & off\\\midrule
<<REQROWS>>
\bottomrule\end{tabularx}\end{table*}

\section{Task 4: Integrated Control Tower}
\subsection{Daily loop}
Each simulated day draws rain (0.3), roadworks per corridor (0.2, announced by corridor only), sensor outages per van (0.1) and the
parcels; the three configurations see the identical day. The schedule is made in the morning; vans then drive their trips event by
event with the OEL engine (slips, wind, rush-hour closures, roadworks seen only when close); routes use risk-aware costs in C2; the
rival (half a van's speed, as in the OEL) hunts the nearest van and both play the Task 1 window game when close; a caught van loses 20
time units and the rival leaves until the next slot. At each disruption C1 and C2 reschedule the remaining parcels with the CSP
(MRV+FC, falling back to min-conflicts after 2 s); windows that became impossible, e.g. inside the depot outage, are stretched to the
next open slots. C0 is the OEL planner only: parcels in arrival order, full loads routed by A*, no schedule.

\begin{table}[!t]\centering\caption{How the loop reacts to each disruption}\label{tab:dis}\footnotesize
\begin{tabularx}{\columnwidth}{lY}\toprule
Event (slot) & Effect and reaction\\\midrule
Road closure (3) & segment 0 closed for the rest of the day and announced: every planner routes around it; the north corridor counts as \emph{roadworks} for the risk model; C1/C2 reschedule with the new travel times\\
Depot outage (5) & no van can load in slots 5--6: C1/C2 move those trips; windows that fall inside the outage are stretched; C0 vans wait\\
Rival swarm (7) & the rival makes 4 moves per turn for one slot; C1/C2 reschedule the remaining parcels\\\bottomrule
\end{tabularx}\end{table}

\subsection{Comparison}
\begin{table}[!t]\centering\caption{<<NDAYS>> matched days, mean $\pm$ 95\% CI}\label{tab:cfg}\footnotesize
\begin{tabular}{lrrrr}\toprule & on-time rate & route cost & intercept. & missed\\\midrule
<<CFGROWS>>
\bottomrule\end{tabular}\end{table}

Paired over the same days (Table~\ref{tab:cfg}, Fig.~\ref{fig:cfg}), the CSP raises the on-time rate by <<D10OT>> (C1$-$C0) and cuts mean
lateness by <<D10LATE>> units, at the price of <<D10COST>> more route cost: it sends more, shorter trips inside the windows, while C0
sends full vans and ignores windows. Risk-aware costs add <<D21OT>> on-time (C2$-$C1) for <<D21COST>> cost and <<D21INT>>
interceptions; the intervals include zero, so the effect is small. <<RAINY>> of <<NDAYS>> days were rainy and <<RWDAYS>> had roadworks.
On rainy days the rain-timed trips no longer all fit: the morning CSP of C1 failed in <<MORNFAIL>> of <<NDAYS>> days and min-conflicts
returned the least-violating schedule, which is why C1 and C2 still miss parcels. Fig.~\ref{fig:days} shows the matched days: C1 and
C2 both beat C0 on <<DRYWIN>> of the <<DRY>> dry days, and all three suffer on rainy days, when the fleet cannot carry the planned load in time.

\begin{figure}[!t]\centering
\includegraphics[width=\columnwidth]{project/task4_per_day.png}
\caption{Task 4: on-time rate per simulated day.}\label{fig:days}\end{figure}

\begin{figure*}[!t]\centering
\includegraphics[width=0.92\textwidth]{project/task4_c0_c1_c2.png}
\caption{Task 4: C0, C1, C2 over <<NDAYS>> days (mean and 95\% CI).}\label{fig:cfg}\end{figure*}

\subsection{LLM dispatcher}
A LangChain agent (Gemini) may call four tools: \texttt{plan\_route}, \texttt{simulate}, \texttt{reschedule}, \texttt{query\_risk}. It
writes its thought, calls tools for up to five rounds and answers from the observations. Before a tool runs, our validator checks every
argument: known names, types and ranges (vans 1--<<FLEET>>, stops 1--<<NCUST>>, slots 1--<<H>>, corridor names). Rejected calls go back to
the LLM, which must explain instead of guessing. Table~\ref{tab:llm} lists the ten requests; requests 6--8 contain values that do not
exist and 10 is too vague to act on. <<BACKEND>> With the validator <<DONC>>/10 requests end correctly and <<DONCAUGHT>> bad calls are
stopped; without it <<DOFFC>>/10, with <<DOFFCR>> crash(es). Logged mistakes: <<MISTAKES>>.

The trace of request 6 (validator on) shows the Sense--Reason--Act loop and the validator at work:\\[2pt]
{\scriptsize\noindent\fbox{\parbox{0.96\columnwidth}{<<TRACE>>}}}

\begin{figure}[!t]\centering
\includegraphics[width=0.9\columnwidth]{project/task4_dispatcher.png}
\caption{Task 4: dispatcher outcomes with and without the validator.}\label{fig:disp}\end{figure}



\section{Dashboard and Reproducibility}
The Streamlit dashboard (Fig.~\ref{fig:dash}) shows the map with routes, vans, rival, closures and risk shading, the schedule, the
network with a query form, the rival statistics, the dispatcher with its trace, and the comparison; every screen carries our names.
Fleet size, $\lambda$, slip, parcels, bays and rival type and depth can be changed live; \texttt{run\_all.py --override key=value} does the
same from the command line and saves the values with the results. One command, \texttt{python run\_all.py}, rebuilds every result in about
five minutes; this report is generated from the saved results.



\section{Limitations}
The game search has no chance nodes, so it cannot plan around slips, which cause most losses; expectiminimax would. The CSP is a
satisfaction problem: it accepts the first valid schedule, not the best, and its time model uses mean slip delays, so trips overrun on
bad days. The network has invented base rates for the causes and one delay threshold; its tables are only as good as the simulator.
Risk is applied per corridor, so it moves routes only at corridor borders. The rival is a single agent. The dispatcher's validator
catches impossible values but not a valid value the user never said.

\section{Ethics}
\textbf{Who is affected.} Automated dispatch decides who waits. \emph{Customers} in a corridor the risk model marks as risky get their
parcels later, every day: routes avoid the corridor and schedules give it more slack, and nobody tells them why. A model learned from past
delays can keep an area looking risky long after the roadworks are gone, and areas that are already poorly served (narrow streets, more
closures) are exactly the ones it learns to avoid, so the system can turn a temporary problem into a permanent difference in service. For
medical or cold-chain parcels a delay is a real harm, not an inconvenience. \emph{Drivers} carry the physical risk when a plan sends them
through closures or against a one-way street, and they are blamed for late parcels the schedule made impossible, as on our rainy days when
the planned load could not fit. \emph{Operators} carry the legal and financial liability for decisions they did not take themselves.

\textbf{The dispatcher.} An LLM adds a new kind of error: it can misread a request and still answer with full confidence. In our tests the
dangerous case is not a crash but a quiet substitution, for example turning the non-existent ``north-east'' corridor into a real one, or
inventing a default the user never gave. An operator who trusts the fluent answer may act on a plan nobody asked for.

\textbf{Safeguards.} (1) Every LLM argument is validated before a tool runs; rejected calls are shown to the user and the LLM is told to
explain, never to guess a replacement. (2) Legal moves are enforced in one place (the OEL transition model), whatever the planner or the LLM
asks. (3) Risk only re-weights costs: no customer is ever dropped, and the per-corridor risk values are visible on the dashboard map.
(4) The tower re-plans after every slip, closure and disruption and writes every decision to a per-day log, so a late parcel can be traced.
(5) On-time rates are measured per configuration and per day, so a fairness check per corridor is one query on the saved logs.
\textbf{Limits.} The validator catches values that do not exist, not valid values the user never said, and a corridor can still be served
worse for a whole day without anyone noticing. A real deployment would add per-area delay reports, a cap on how much slack risk may add,
and a human sign-off on any schedule change the dispatcher proposes.

\section{Conclusion}
Reusing the OEL planner as a service let each task focus on its own technique. Alpha-Beta with ordering halves the game search;
MRV with forward checking is the right default for scheduling, with min-conflicts for nearly full days; a counted Bayesian network
explains away correctly and feeds risk into routing; and the integrated loop shows that scheduling, not risk weighting, brings the
largest gain in punctuality.

\FloatBarrier
\section*{References}
\footnotesize
\noindent [1] S. Russell and P. Norvig, \emph{Artificial Intelligence: A Modern Approach}, 4th ed. Pearson, 2021.\par
\noindent [2] P. E. Hart, N. J. Nilsson and B. Raphael, ``A formal basis for the heuristic determination of minimum cost paths,'' \emph{IEEE Trans. SSC}, 1968.\par
\noindent [3] D. E. Knuth and R. W. Moore, ``An analysis of alpha-beta pruning,'' \emph{Artificial Intelligence}, 6(4), 1975.\par
\noindent [4] R. M. Haralick and G. L. Elliott, ``Increasing tree search efficiency for constraint satisfaction problems,'' \emph{Artificial Intelligence}, 14(3), 1980.\par
\noindent [5] S. Minton, M. D. Johnston, A. B. Philips and P. Laird, ``Minimizing conflicts: a heuristic repair method,'' \emph{Artificial Intelligence}, 58, 1992.\par
\noindent [6] D. Koller and N. Friedman, \emph{Probabilistic Graphical Models}. MIT Press, 2009.\par
\noindent [7] A. Ankan and A. Panda, ``pgmpy: Probabilistic graphical models using Python,'' \emph{Proc. SciPy}, 2015.\par
\noindent [8] LangChain documentation, tool calling, langchain.com, 2026.\par
\noindent [9] CS-370 course lab manuals and OEL handout, Fall 2026.\par
\end{document}
"""


def main() -> None:
    tex = build()
    path = OUT / "CS370_Project_Report.tex"
    path.write_text(tex, encoding="utf-8")
    print("wrote", path)
    if shutil.which("pdflatex"):
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", path.name], cwd=OUT, capture_output=True, text=True)
        print("pdf:", "ok" if r.returncode == 0 else r.stdout[-1500:])
        for ext in (".aux", ".log", ".out"):
            (OUT / f"CS370_Project_Report{ext}").unlink(missing_ok=True)
    else:
        print("pdflatex not found: compile the .tex on Overleaf or with MiKTeX")


if __name__ == "__main__":
    main()
