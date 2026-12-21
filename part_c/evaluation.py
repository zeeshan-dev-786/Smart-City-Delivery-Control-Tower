"""Part C: Custom weighted evaluation function (6 features) for adversarial search."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json

from config.settings import CONFIG_DIR
from environment.rival import rival_target
from environment.transitions import get_legal_actions
from environment.world import CARDINAL_DIRS, GridWorld
from part_c.game_state import GameState

TUNED_WEIGHTS_PATH = CONFIG_DIR / "tuned_weights.json"
WIN_SCORE = 1000.0


@dataclass(frozen=True)
class EvalWeights:
    """Weights of the evaluation function E(s) = sum of weight * feature."""

    w_progress: float = 250.0    # F1: fraction of parcels delivered
    w_stop_dist: float = 60.0    # F2: road distance to the nearest undelivered stop
    w_rival_dist: float = 45.0   # F3: separation between agent and rival
    w_mobility: float = 20.0     # F4: number of escape routes (anti-cornering)
    w_terrain: float = 15.0      # F5: cheap cell, few closed neighbours
    w_rival_goal: float = 40.0   # F6: how far the rival is from what its type wants


DEFAULT_WEIGHTS = EvalWeights()


def load_tuned_weights() -> EvalWeights:
    """Weights chosen by the Part C tuning experiment (defaults if it has not been run yet)."""
    if TUNED_WEIGHTS_PATH.exists():
        with TUNED_WEIGHTS_PATH.open("r", encoding="utf-8") as f:
            return EvalWeights(**json.load(f)["weights"])
    return DEFAULT_WEIGHTS


def save_tuned_weights(weights: EvalWeights, stamp_line: str) -> None:
    with TUNED_WEIGHTS_PATH.open("w", encoding="utf-8") as f:
        json.dump({"stamp": stamp_line, "weights": asdict(weights)}, f, indent=2)


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def nearest_undelivered(
    world: GridWorld, agent_pos: tuple[int, int], delivered_mask: int
) -> tuple[tuple[int, int] | None, float]:
    """Nearest undelivered stop by road distance (walls, one-way streets, wind), and that distance."""
    best_stop, best_dist = None, float("inf")
    for i, stop in enumerate(world.delivery_stops):
        if delivered_mask & (1 << i):
            continue
        dist = world.road_distance(stop).get(agent_pos, float("inf"))
        if best_stop is None or dist < best_dist:
            best_stop, best_dist = stop, dist
    return best_stop, best_dist


def evaluate_game_state(
    world: GridWorld,
    state: GameState,
    goal_mask: int,
    weights: EvalWeights = DEFAULT_WEIGHTS,
) -> float:
    """Evaluate ``state`` from MAX's (delivery agent's) perspective."""
    if state.delivered_mask == goal_mask:
        return WIN_SCORE + 5.0 * state.steps_remaining   # earlier wins are better
    if state.agent_pos == state.rival_pos:
        return -WIN_SCORE - 5.0 * state.steps_remaining  # earlier losses are worse

    max_cost = float(max(world.instance["terrain_cost"].values()))
    next_stop, stop_dist = nearest_undelivered(world, state.agent_pos, state.delivered_mask)

    # F1 in [0, 1]: delivery progress, the goal itself
    f_progress = bin(state.delivered_mask).count("1") / len(world.delivery_stops)

    # F2 in [-1, 0]: real road distance, so walls and one-way streets do not fool the agent
    f_stop_dist = -min(1.0, stop_dist / (world.size * max_cost / 2.0))

    # F3 in [0, 1]: distance to the rival; beyond 10 cells more distance is no safer
    f_rival_dist = min(manhattan(state.agent_pos, state.rival_pos), 10) / 10.0

    # F4 in [0, 1]: legal moves, because a cornered agent is easy to catch
    f_mobility = len(
        get_legal_actions(world, state.agent_pos, at_time=state.time_step, include_wait=False)
    ) / 4.0

    # F5 in [-2, 0]: expensive cell, plus neighbours that are temporarily closed
    closed_neighbours = sum(
        world.temp_blocks.is_blocked(
            (state.agent_pos[0] + dr, state.agent_pos[1] + dc), at_time=state.time_step
        )
        for dr, dc in CARDINAL_DIRS
    )
    f_terrain = -float(world.cost_map[state.agent_pos]) / max_cost - 0.25 * closed_neighbours

    # F6 in [0, 1]: distance of the rival from its own target (agent, next stop or midpoint).
    # MIN minimises E, so this term is what makes each rival type behave differently.
    target = rival_target(world.adversary_type, state.agent_pos, next_stop)
    f_rival_goal = manhattan(state.rival_pos, target) / (2.0 * world.size)

    return (
        weights.w_progress * f_progress
        + weights.w_stop_dist * f_stop_dist
        + weights.w_rival_dist * f_rival_dist
        + weights.w_mobility * f_mobility
        + weights.w_terrain * f_terrain
        + weights.w_rival_goal * f_rival_goal
    )
