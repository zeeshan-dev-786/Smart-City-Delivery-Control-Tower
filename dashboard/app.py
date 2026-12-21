"""Smart City Delivery Control Tower: the project dashboard.

    streamlit run dashboard/app.py

Sidebar: configuration (C0/C1/C2), day, disruptions on/off and live instance changes (viva).
Tabs: Map (routes, vans, rival, closures, risk), Schedule, Risk (Bayesian network), Rival (Task 1),
Dispatcher (LLM with validator), Comparison (C0/C1/C2 over many days).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from config.settings import stamp  # noqa: E402
from project.city import CORRIDORS  # noqa: E402
from project.context import build_context  # noqa: E402
from project.figures import PROJECT_FIG_DIR, draw_city  # noqa: E402
from project.settings import PROJECT_RESULTS_DIR, load_project_settings  # noqa: E402

VAN_COLORS = ["#e8590c", "#7048e8", "#0f6e70", "#1c7ed6", "#c2255c", "#2b8a3e"]

st.set_page_config(page_title="Delivery Control Tower", layout="wide")
st.markdown(f"**{stamp()}**")
st.title("Smart City Delivery Control Tower")


@st.cache_resource(show_spinner="Building the city and learning the Bayesian network (about 30 s, once)...")
def load(overrides: tuple[str, ...]):
    from task3_risk.experiments import learn_network

    ctx = build_context(overrides=list(overrides))
    records, cpts, bn = learn_network(ctx)
    return ctx, cpts, bn


@st.cache_data(show_spinner="Simulating the day...")
def run_day(overrides: tuple[str, ...], config: str, seed: int, with_disruptions: bool):
    from task4_tower.day import Day

    ctx, _, bn = load(overrides)
    day = Day(ctx, bn, config, seed, disruptions=None if with_disruptions else (), record=True)
    metrics = day.run()
    return metrics, day.replay(), sorted(day.roadwork_cells), sorted(day.closed)


def result(name: str):
    path = PROJECT_RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ------------------------------------------------------------------ sidebar
base = load_project_settings()
with st.sidebar:
    st.caption(stamp())
    st.header("Today")
    config = st.radio("Configuration", ["C0", "C1", "C2"], index=2, horizontal=True,
                      help="C0 = OEL planner only, C1 = + CSP schedule, C2 = + risk-aware costs")
    day_no = st.number_input("Day", min_value=0, max_value=999, value=0, step=1)
    with_disruptions = st.checkbox("Disruptions of the instance (slots 3, 5, 7)", value=True)
    st.header("Live instance changes (viva)")
    fleet = st.number_input("Fleet size", 1, 8, base.fleet_size)
    lam = st.number_input("Risk factor lambda", 0.0, 3.0, base.risk_lambda, step=0.05)
    slip = st.number_input("Slip probability", 0.0, 0.9, base.slip_probability, step=0.01)
    ppd = st.number_input("Parcels per day", 10, 110, base.parcels_per_day, step=1)
    bays = st.number_input("Charging bays", 1, 4, base.charging_bays)
    rival = st.selectbox("Rival type", ["chaser", "blocker", "interceptor"], index=["chaser", "blocker", "interceptor"].index(base.adversary))
    depth = st.number_input("Rival search depth", 1, 6, base.adversary_search_depth)

overrides = []
for key, val, default in (("fleet_size", fleet, base.fleet_size), ("risk_lambda", lam, base.risk_lambda),
                          ("slip_probability", slip, base.slip_probability), ("parcels_per_day", ppd, base.parcels_per_day),
                          ("charging_bays", bays, base.charging_bays), ("adversary", rival, base.adversary),
                          ("adversary_search_depth", depth, base.adversary_search_depth)):
    if val != default:
        overrides.append(f"{key}={val}")
overrides_t = tuple(overrides)
if overrides:
    st.info("Live changes: " + ", ".join(overrides))

ctx, cpts, bn = load(overrides_t)
seed = ctx.settings.seed + 9000 + int(day_no)
try:
    metrics, replay, roadworks, closed = run_day(overrides_t, config, seed, with_disruptions)
except RuntimeError as exc:  # e.g. more parcels than the fleet can carry
    st.error(f"This instance cannot be run: {exc}")
    st.stop()

L = ctx.settings.slot_length
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("On time", f"{metrics['on_time']}/{metrics['parcels']}", f"{metrics['on_time_rate']:.0%}")
c2.metric("Delivered", metrics["delivered"])
c3.metric("Route cost", f"{metrics['total_cost']:.0f}")
c4.metric("Rival interceptions", metrics["interceptions"])
c5.metric("Weather", "rain" if metrics["rain"] else "dry",
          ", ".join(f"roadworks {CORRIDORS[k]}" for k in metrics["roadworks_corridors"]) or "no roadworks")

tabs = st.tabs(["Map", "Schedule", "Risk", "Rival", "Dispatcher", "Comparison"])

# ------------------------------------------------------------------ map
with tabs[0]:
    slot = st.slider("Show the day up to the end of slot", 1, ctx.settings.horizon_slots + 2, ctx.settings.horizon_slots + 2)
    t_end = slot * L
    from task3_risk.risk import corridor_risk

    rush = slot in ctx.settings.rush_hour_slots
    risk = corridor_risk(bn, metrics["rain"], rush, set(metrics["roadworks_corridors"]) | {ctx.corridor_of_cell[c] for c in closed})
    show_risk = st.checkbox("Shade cells by risk-aware cost multiplier (C2)", value=config == "C2")
    low = min(risk.values())  # shade only the extra risk, so the riskier corridors stand out
    shade = {cell: ctx.settings.risk_lambda * (risk[k] - low) for cell, k in ctx.corridor_of_cell.items()} if show_risk else None
    whole_day = st.checkbox("Show the whole day's trails (otherwise only this slot)", value=False)
    t_start = 0.0 if whole_day else (slot - 1) * L
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    draw_city(ax, ctx.world, shade=shade)
    for (r, c), d in ctx.world.one_way_streets.items():
        ax.annotate("", xy=(c + 0.35 * d[1], r + 0.35 * d[0]), xytext=(c - 0.35 * d[1], r - 0.35 * d[0]),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=0.7))
    for i, cell in enumerate(ctx.customers):
        ax.scatter([cell[1]], [cell[0]], s=110, c="white", edgecolors="black", zorder=4)
        ax.text(cell[1], cell[0], str(i + 1), ha="center", va="center", fontsize=6, zorder=5)
    for cells, color, label in ((roadworks, "#f59f00", "roadworks"), (closed, "#d6336c", "closed road")):
        if cells:
            ax.scatter([c for _, c in cells], [r for r, _ in cells], marker="x", s=60, c=color, label=label, zorder=6)
    for v in replay["vans"]:
        pts = [p for t, p in v["path"] if t <= t_end]
        trail = [p for t, p in v["path"] if t_start <= t <= t_end] or pts[-1:]
        if pts:
            ys, xs = zip(*trail)
            col = VAN_COLORS[(v["van"] - 1) % len(VAN_COLORS)]
            ax.plot(xs, ys, "-", color=col, lw=2.0 if not whole_day else 1.0, alpha=0.75)
            ax.scatter([xs[-1]], [ys[-1]], s=160, c=col, edgecolors="white", zorder=7, label=f"van {v['van']}")
    rpts = [p for t, p in replay["rival"] if t <= t_end]
    if rpts:
        ax.scatter([rpts[-1][1]], [rpts[-1][0]], s=200, c="black", marker="D", zorder=8, label="rival")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax.set_title(f"{config}, day {day_no}, up to slot {slot}", fontsize=10)
    fig.text(0.5, 0.01, stamp(), ha="center", fontsize=7)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("White circles: customers (stops 1-6 are the OEL stops). Lines: where each van drove. "
               "Arrows: one-way streets. Red shading: how much more a cell costs than in the safest corridor "
               "(lambda x extra P(delay)). " + ", ".join(f"{CORRIDORS[k]} P(delay) {v:.2f}" for k, v in risk.items()))
    st.subheader("Events")
    st.dataframe(pd.DataFrame(metrics["events"]), width="stretch")

# ------------------------------------------------------------------ schedule
with tabs[1]:
    st.subheader("Parcels")
    rows = []
    for pid, p in replay["parcels"].items():
        done = p["delivered_at"]
        due = (p["window"][1] + 1) * L
        rows.append({"parcel": int(pid), "stop": ctx.customers.index(tuple(p["cell"])) + 1, "kind": p["kind"],
                     "window (slots)": f"{p['window'][0] + 1}-{p['window'][1] + 1}",
                     "delivered in slot": None if done is None else int(done // L) + 1,
                     "on time": None if done is None else done <= due + 1e-6})
    st.dataframe(pd.DataFrame(rows).sort_values("parcel"), width="stretch", height=420)
    st.subheader("Schedules made today")
    st.dataframe(pd.DataFrame(metrics["schedules"]) if metrics["schedules"] else
                 pd.DataFrame([{"note": "C0 has no schedule: parcels go out in arrival order"}]), width="stretch")

# ------------------------------------------------------------------ risk
with tabs[2]:
    left, right = st.columns(2)
    with left:
        st.subheader("Ask the Bayesian network")
        corr = st.selectbox("Corridor", CORRIDORS)
        q_rain = st.selectbox("Weather", ["unknown", "rain", "clear"])
        q_rush = st.selectbox("Rush hour", ["unknown", "yes", "no"])
        q_rw = st.selectbox("Roadworks announced", ["unknown", "yes", "no"])
        from task3_risk.inference import delay_given
        from task3_risk.risk import corridor_evidence

        ev = corridor_evidence(None if q_rain == "unknown" else q_rain == "rain",
                               None if q_rush == "unknown" else q_rush == "yes",
                               None if q_rw == "unknown" else q_rw == "yes")
        p = delay_given(bn, ev)
        st.metric(f"P(delay) in the {corr} corridor", f"{p:.3f}",
                  f"cost x {1 + ctx.settings.risk_lambda * p:.3f} (lambda {ctx.settings.risk_lambda})")
        st.caption(f"Evidence: {ev or 'none'}")
    with right:
        img = PROJECT_FIG_DIR / "task3_network.png"
        if img.exists():
            st.image(str(img))
    st.subheader("Probability tables (counted from simulator runs)")
    for node in ("Congestion", "Delay"):
        st.markdown(f"**P({node} | {', '.join(cpts[node]['parents'])})**")
        st.dataframe(pd.DataFrame([{**r["parents"], "runs": r["count"], f"P({node}={cpts[node]['states'][1]})": r["p"][1]}
                                   for r in cpts[node]["rows"]]), width="stretch")

# ------------------------------------------------------------------ rival
with tabs[3]:
    t1 = result("task1_rival.json")
    st.write(f"Rival: **{ctx.settings.adversary}**, search depth **{ctx.settings.adversary_search_depth}**. "
             f"Within 5 cells of a van, both play Alpha-Beta in a 7x7 window game.")
    hits = [e for e in metrics["events"] if e["event"] == "interception"]
    st.write(f"Interceptions today: {len(hits)}")
    if hits:
        st.dataframe(pd.DataFrame(hits), width="stretch")
    if t1:
        st.subheader("Task 1 results")
        st.dataframe(pd.DataFrame([{"depth": r["depth"], "Minimax nodes": r["minimax_nodes"]["mean"],
                                    "Alpha-Beta nodes": r["alpha_beta_ordered_nodes"]["mean"],
                                    "saved %": r["saved_ordered_pct"]} for r in t1["depth_comparison"]]),
                     width="stretch")
        g = t1["games"]
        st.write(f"{g['n_games']} games: {g['wins']} wins, {g['draws']} draws, {g['losses']} losses "
                 f"(loss rate 95% CI {g['loss_ci_95'][0]:.2f} to {g['loss_ci_95'][1]:.2f})")
        for name in ("task1_nodes_per_depth.png", "task1_outcomes.png"):
            if (PROJECT_FIG_DIR / name).exists():
                st.image(str(PROJECT_FIG_DIR / name))

# ------------------------------------------------------------------ dispatcher
with tabs[4]:
    from task4_tower.dispatcher import Dispatcher
    from task4_tower.llm_experiments import REQUESTS
    from task4_tower.tools import ControlTower

    st.write("Type a request. The LLM can only act through four tools; every argument is checked before a tool runs.")
    example = st.selectbox("Example requests", [""] + [r["text"] for r in REQUESTS])
    text = st.text_input("Request", value=example)
    validate_on = st.checkbox("Validator on", value=True)
    backend = st.radio("Backend", ["replay", "live", "offline"], horizontal=True,
                       help="replay = stored Gemini replies, live = ask Gemini (needs GEMINI_API_KEY), offline = rule parser")
    if st.button("Send") and text.strip():
        d = Dispatcher(ControlTower(ctx, bn, seed), use_validation=validate_on, backend=backend)
        out = d.dispatch(text)
        st.caption(f"Backend: {out['backend']}")
        for step in out["trace"]:
            stage = step["stage"]
            body = {k: v for k, v in step.items() if k != "stage"}
            st.markdown(f"**{stage}** - {json.dumps(body, default=str)[:900]}")
        if out["validation_errors"]:
            st.error("Validator: " + " | ".join(out["validation_errors"]))
        if out["runtime_error"]:
            st.error("Tool crashed: " + out["runtime_error"])
        if out["final_answer"]:
            st.success(out["final_answer"])

# ------------------------------------------------------------------ comparison
with tabs[5]:
    t4 = result("task4_comparison.json")
    if t4:
        rows = [{"config": c, **{k: f"{v['mean']:.3f} +- {v['margin']:.3f}" for k, v in t4["summary"][c].items()}}
                for c in t4["summary"]]
        st.write(f"{t4['n_days']} simulated days, the same days for every configuration (mean +- 95% CI).")
        st.dataframe(pd.DataFrame(rows), width="stretch")
        img = PROJECT_FIG_DIR / "task4_c0_c1_c2.png"
        if img.exists():
            st.image(str(img))
    else:
        st.info("Run `python run_all.py` to fill this tab.")

st.markdown("---")
st.caption(stamp())
