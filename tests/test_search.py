"""Part B: planners, heuristics, closures and constraints."""

import pytest

from environment.world import GridWorld
from part_b.astar import astar_search
from part_b.comparisons import verify_heuristics
from part_b.search_problem import DeliverySearchProblem
from part_b.ucs import ucs_search
from part_c.episode import plan_mission


@pytest.fixture
def world():
    return GridWorld.from_config()


@pytest.mark.parametrize("heuristic", ["twist_mst", "manhattan_min", "farthest_stop", "manhattan_mst", "nearest_road"])
def test_admissible_heuristics_find_the_optimum(world, heuristic):
    optimum = ucs_search(DeliverySearchProblem(world)).cost
    assert astar_search(DeliverySearchProblem(world), heuristic).cost == pytest.approx(optimum)


def test_heuristic_proof_holds_empirically(world):
    good, bad = verify_heuristics(DeliverySearchProblem(world), ("twist_mst", "weighted_twist_mst"))
    assert good["overestimates"] == good["consistency_violations"] == 0
    assert bad["overestimates"] > 0


@pytest.mark.parametrize("algorithm", ["BFS", "UCS", "DLS", "IDS", "Greedy", "A*"])
def test_every_planner_serves_all_stops_legally(world, algorithm):
    result = plan_mission(world, world.start, world.delivery_stops, algorithm)
    assert result.found and set(world.delivery_stops) <= set(result.path)
    for cell, action, nxt in zip(result.path, result.actions, result.path[1:]):
        assert world.static_move_legal(cell, action) and nxt == (cell[0] + action[0], cell[1] + action[1])


def test_known_closure_is_respected_from_time_zero(world):
    """Regression: closures used to be ignored when planning started at t = 0."""
    closed = (11, 20)
    blocked = frozenset({(closed, 40)})
    problem = DeliverySearchProblem(world, stops=((15, 23),), active_blocks=blocked)
    result = astar_search(problem)
    assert result.found and closed not in result.path


def test_required_order_and_avoided_terrain(world):
    stops = world.delivery_stops
    ordered = plan_mission(world, world.start, stops, "A*", required_order=(stops[2],))
    assert ordered.cost > plan_mission(world, world.start, stops, "A*").cost
    dry = plan_mission(world, world.start, stops, "A*", avoid_terrains=("ford",))
    assert dry.found and all(world.grid[c] != 3 for c in dry.path if c not in stops)
