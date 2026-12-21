"""Streamlit UI for the Autonomous Delivery Agent (Part E Integration).

Start with:  streamlit run part_e/app.py

Sidebar: algorithm and heuristic, optional natural-language request (Part D), live viva controls
(probabilities, rival, stop locations, twist flags). Main area: map, metrics, trace, activity log.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DLS_DEPTH_LIMIT, PROPOSED_THIRD_TWIST, stamp
from environment.world import ONE_WAY_TWIST, RIVAL_TYPES, WIND_TWIST
from part_b.heuristics import HEURISTICS
from part_e.integration import AgentController
from part_e.visualizer import render_episode_figure

st.set_page_config(page_title="Autonomous Delivery Agent", layout="wide")

if "ctrl" not in st.session_state:
    st.session_state.ctrl = AgentController()
    st.session_state.animating = False
ctrl: AgentController = st.session_state.ctrl
world = ctrl.world

LOG_STYLES = (
    ("Delivered", st.success, "📦"),
    ("intercepted", st.error, "🚨"),
    ("rejected", st.error, "🚨"),
    ("Slipped", st.warning, "⚠️"),
    ("Wind drift", st.warning, "💨"),
    ("road block", st.warning, "🚧"),
    ("Rival is close", st.warning, "🛡️"),
    ("Part D", st.info, "🧠"),
)


def show_map() -> None:
    # A modest resolution and no layout pass keep the animation smooth, also on battery power.
    st.pyplot(render_episode_figure(ctrl.episode), dpi=110, bbox_inches=None)


def show_metrics() -> None:
    ep = ctrl.episode
    st.subheader("📊 Metrics")
    for label, value in (
        ("Time step", ep.time_step),
        ("Total cost", f"{ep.total_cost:.1f}"),
        ("Delivered", f"{len(ep.delivered_order)}/{len(world.delivery_stops)}"),
        ("Slips", ep.slips),
        ("Wind drifts", ep.wind_drifts),
        ("Replans", ep.total_replans),
    ):
        st.metric(label, value)
    if ep.last_search is not None:
        plan = ep.last_search
        st.info(
            f"Last plan: **{plan.algorithm}** ({plan.heuristic_name}), found = {plan.found}, "
            f"cost = {plan.cost:.1f}, nodes = {plan.nodes_expanded}"
        )
    if ep.delivered_order:
        st.markdown("**Delivery order**")
        for i, stop in enumerate(ep.delivered_order, start=1):
            st.write(f"{i}. Stop {world.delivery_stops.index(stop) + 1} at {stop}")


def show_outcome() -> None:
    status = ctrl.episode.status
    if status == "all_delivered":
        st.success("✅ All stops delivered successfully!")
    elif status == "intercepted":
        st.error("❌ Agent was intercepted by the rival!")
    elif status == "out_of_time":
        st.warning("⚠️ Time limit reached.")


def show_trace() -> None:
    out = ctrl.last_dispatch
    if out is None:
        return
    with st.expander(f"🧠 Part D trace ({out['backend']}), success = {out['success']}", expanded=True):
        if out["final_answer"]:
            st.write(out["final_answer"])
        for error in out["validation_errors"]:
            st.error(f"Validator: {error}")
        if out["runtime_error"]:
            st.error(out["runtime_error"])
        st.json(out["trace"], expanded=False)


def show_log() -> None:
    st.subheader("📋 Activity log")
    with st.container(height=280):
        for entry in ctrl.episode.event_log:
            for word, box, icon in LOG_STYLES:
                if word in entry:
                    box(f"{icon} {entry}")
                    break
            else:
                st.caption(entry)


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("Planner")
    algorithm = st.selectbox("Search algorithm", ["A*", "UCS", "BFS", "Greedy", "IDS", "DLS"])
    heuristic = st.selectbox(
        "Heuristic (A* and Greedy only)",
        [name for name in HEURISTICS if name != "zero"],
        disabled=algorithm not in ("A*", "Greedy"),
    )
    dls_limit = st.slider("DLS depth limit", 5, 60, DLS_DEPTH_LIMIT, disabled=algorithm != "DLS")
    ctrl.select_planner(algorithm, heuristic, dls_limit)

    request = st.text_input(
        "Natural-language request (Part D, optional)",
        placeholder="e.g. deliver stop 1 first and avoid ford",
    )
    st.caption(f"Dispatcher: {ctrl.dispatcher.backend}")

    with st.expander("⚙️ Live viva: probabilities and rival depth"):
        ctrl.update_parameters(
            slip_probability=st.slider("Slip probability", 0.0, 0.5, float(world.instance["slip_probability"]), 0.01),
            wind_drift_prob=st.slider("Wind drift probability (east)", 0.0, 0.5, 0.15, 0.01),
            temp_block_prob=st.slider("Closure spawn probability", 0.0, 1.0, 0.25, 0.05),
            max_temp_blocks=st.slider("Max active closures", 0, 40, 3),
            temp_block_duration=st.slider("Closure duration", 1, 40, 5),
            adversary_depth=st.slider("Rival search depth", 2, 6, int(world.instance["adversary_search_depth"])),
        )

    with st.expander("🗺️ Live viva: stops, twists and rival type"):
        number = st.selectbox("Stop to move", range(1, len(world.delivery_stops) + 1))
        row_now, col_now = world.delivery_stops[number - 1]
        row = st.number_input("Row", 0, world.size - 1, row_now, key=f"row{number}")
        col = st.number_input("Column", 0, world.size - 1, col_now, key=f"col{number}")
        twists = {
            WIND_TWIST: st.checkbox("Twist: wind drift", value=True),
            ONE_WAY_TWIST: st.checkbox("Twist: one-way streets", value=True),
            PROPOSED_THIRD_TWIST: st.checkbox("Twist: temporary road blocks", value=True),
        }
        rival = st.selectbox("Rival type", RIVAL_TYPES, index=RIVAL_TYPES.index(world.instance["adversary"]))
        if st.button("Apply and restart", width="stretch"):
            st.session_state.animating = False
            try:
                ctrl.change_instance(number, (int(row), int(col)), twists, rival)
                st.success("Instance changed. The run restarts at the depot.")
            except ValueError as exc:
                st.error(str(exc))

    steps_per_picture = st.slider("Animation speed (steps per picture)", 1, 10, 1)
    start_col, full_col = st.columns(2)
    start = start_col.button("▶ Start", width="stretch")
    full = full_col.button("⏩ Full", width="stretch")
    if st.button("🔄 Reset", width="stretch"):
        ctrl.reset()
        st.session_state.animating = False


def prepare_route() -> bool:
    """Plan through the dispatcher if a request was typed, otherwise with the sidebar settings."""
    if ctrl.episode.status != "running":
        ctrl.reset()
    if request.strip():
        with st.spinner("Asking the dispatcher..."):
            out = ctrl.dispatch_nl(request.strip())
        return bool(out["route_call"]) and out["success"]
    result = ctrl.plan_from_controls()
    return result is not None and result.found


if start:
    st.session_state.animating = prepare_route()
if full:
    st.session_state.animating = False
    if prepare_route():
        while ctrl.step() == "running":
            pass
if st.session_state.animating and not (start or full):
    for _ in range(steps_per_picture):
        st.session_state.animating = ctrl.step() == "running"
        if not st.session_state.animating:
            break

# ----------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------
st.title("🛵 Autonomous Delivery Agent")
st.caption(f"**Group:** {stamp()}")
map_col, info_col = st.columns([3, 1])
with map_col:
    show_map()
with info_col:
    show_metrics()
    show_outcome()
show_trace()
show_log()

if st.session_state.animating:
    time.sleep(0.3)
    st.rerun()
