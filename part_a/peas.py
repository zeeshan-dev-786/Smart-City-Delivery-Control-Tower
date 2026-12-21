"""Part A: PEAS description, environment classification, and agent-type justification."""

from __future__ import annotations

from typing import Any

from config.settings import PROPOSED_THIRD_TWIST, RIVAL_MOVE_PERIOD, stamp
from environment.world import GridWorld


def get_part_a_formalisation(world: GridWorld) -> dict[str, Any]:
    """Return the complete Part A formalisation for our instance and its twists."""
    twists = world.instance["twists"]
    n_stops = len(world.delivery_stops)
    terrain = ", ".join(f"{name}={cost}" for name, cost in world.instance["terrain_cost"].items())
    return {
        "stamp": stamp(),
        "instance_id": world.instance["instance_id"],
        "twists": twists + [PROPOSED_THIRD_TWIST],
        "peas": {
            "Performance_measure": (
                f"Maximize completed parcel deliveries (all {n_stops} stops) while minimizing cumulative "
                "terrain travel cost, avoiding permanent obstacles, respecting one-way street "
                "directions, adapting to wind drift and temporary road closures, and evading "
                "interception by the rival agent."
            ),
            "Environment": (
                f"{world.size}x{world.size} grid city with 4 terrain types ({terrain}), "
                f"{world.instance['obstacle_density']*100:.1f}% permanent obstacles, "
                f"1 depot at {world.start}, {n_stops} delivery stops, slip probability {world.slip_probability}, "
                f"{world.adversary_type} rival (search depth {world.adversary_depth}, moves every "
                f"{RIVAL_MOVE_PERIOD}nd step), assigned twists "
                f"({', '.join(twists)}), and proposed twist ({PROPOSED_THIRD_TWIST})."
            ),
            "Actuators": (
                "Cardinal movement actions (UP, DOWN, LEFT, RIGHT) and WAIT in place (cost 1.0) "
                "to let temporary road closures expire. A move may end elsewhere because of slips "
                "and wind drift, and one-way streets forbid some moves."
            ),
            "Sensors": (
                "Agent grid coordinates, the full terrain cost map, one-way street "
                "orientations, wind direction and drift probability, active temporary road-block coordinates and expiry times, "
                "delivered parcel set, and rival interceptor coordinates."
            ),
        },
        "environment_classification": {
            "Observable": {
                "classification": "Fully observable (at each decision step)",
                "justification": (
                    "Neither assigned twist is fog_partial_observability; the agent observes the "
                    "26x26 grid, one-way street directions, active temporary road closures, and "
                    "the rival's position at each step (though future random events are unknown)."
                ),
            },
            "Deterministic": {
                "classification": "Stochastic",
                "justification": (
                    f"Movement has slip probability {world.slip_probability}, the wind_drift twist "
                    "randomly pushes the agent in the prevailing wind direction, and "
                    "random_temporary_road_blocks spawn closures probabilistically over time."
                ),
            },
            "Episodic_vs_Sequential": {
                "classification": "Sequential",
                "justification": (
                    "Every move changes the agent's position, delivered parcel set, time step "
                    "(affecting temporary block expiry), and exposure to one-way street detours."
                ),
            },
            "Static_vs_Dynamic": {
                "classification": "Dynamic",
                "justification": (
                    f"The {world.adversary_type} rival moves while the agent drives, and temporary road blocks open and "
                    "close as time advances, changing traversability during execution."
                ),
            },
            "Discrete_vs_Continuous": {
                "classification": "Discrete",
                "justification": (
                    "Positions, the five actions and time steps are discrete, and so are the twists: "
                    "wind pushes by exactly one cell, streets have one of four directions, and "
                    "closures last a whole number of steps."
                ),
            },
            "Single_vs_Multi_agent": {
                "classification": "Multi-agent (competitive)",
                "justification": (
                    f"An adversarial {world.adversary_type} rival (search depth {world.adversary_depth}) "
                    "actively predicts and interferes with the delivery agent's route."
                ),
            },
        },
        "agent_type": {
            "recommended": "Utility-based agent",
            "justification": (
                "A utility-based agent is required because multiple valid routes exist to deliver "
                "all parcels, and the agent must trade off terrain costs (2 to 9), one-way "
                "detours, waiting vs detouring around temporary road blocks, wind-drift/slip risk, "
                "and rival interception risk. A goal-based agent alone only checks whether all "
                "stops are visited without optimizing cost/risk trade-offs."
            ),
            "why_simple_reflex_fails": (
                "A simple reflex agent maps only the current percept to an action without memory "
                "or lookahead. It cannot track which parcels have been delivered, cannot "
                "plan multi-stop paths around permanent obstacles or one-way streets (getting "
                "trapped in loops), and cannot anticipate temporary block expirations or the "
                "rival."
            ),
        },
    }
