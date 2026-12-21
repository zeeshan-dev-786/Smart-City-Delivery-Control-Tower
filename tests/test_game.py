"""Part C: Minimax, Alpha-Beta, rival types and the episode engine."""

import pytest

from environment.rival import rival_target
from environment.world import GridWorld
from part_c.alpha_beta import alpha_beta_search
from part_c.episode import DeliveryEpisode, MissionConstraints
from part_c.evaluation import load_tuned_weights
from part_c.game_experiments import sample_close_states
from part_c.minimax import minimax_search


@pytest.fixture
def world():
    return GridWorld.from_config()


def test_alpha_beta_returns_the_minimax_value_with_fewer_nodes(world):
    weights = load_tuned_weights()
    total_mm = total_ab = 0
    for state in sample_close_states(world, 15):
        _, value, nodes = minimax_search(world, state, 3, weights)
        _, ab_value, ab_nodes = alpha_beta_search(world, state, 3, weights)
        assert ab_value == pytest.approx(value) and ab_nodes <= nodes
        total_mm, total_ab = total_mm + nodes, total_ab + ab_nodes
    assert total_ab < total_mm


def test_rival_types_aim_at_different_cells():
    targets = {t: rival_target(t, (0, 0), (10, 10)) for t in ("chaser", "blocker", "interceptor")}
    assert len(set(targets.values())) == 3


def test_agent_replans_after_every_slip(world):
    run = DeliveryEpisode(world, seed=1, with_rival=False, max_steps=400)
    run.run()
    assert run.status == "all_delivered" and run.slips > 0
    assert run.replans["slip"] + run.replans["wind"] >= run.slips


def test_plan_always_starts_at_the_agent(world):
    """Regression: the UI used to follow plans made for an earlier position."""
    run = DeliveryEpisode(world, seed=2, max_steps=200)
    while run.step() == "running":
        if run.planned_actions:
            assert run.planned_path[-len(run.planned_actions) - 1] == run.agent_pos


def test_required_order_is_kept_even_with_a_rival(world):
    first = world.delivery_stops[2]
    for seed in range(5):
        run = DeliveryEpisode(world, seed=seed, constraints=MissionConstraints((first,), ()))
        run.run()
        assert not run.delivered_order or run.delivered_order[0] == first


def test_avoided_terrain_is_never_chosen_near_the_rival(world):
    """Regression: Alpha-Beta used to drive onto terrain that the user wanted to avoid."""
    game_moves = 0
    for seed in range(8):
        run = DeliveryEpisode(world, seed=seed, stochastic=False, constraints=MissionConstraints((), ("ford",)))
        while run.status == "running":
            before, forbidden = run.agent_pos, run.avoid_cells
            run.step()
            assert run.agent_pos == before or run.agent_pos not in forbidden
        game_moves += run.game_moves
    assert game_moves > 0  # the rival really came close


def test_avoided_cells_still_allow_an_open_stop(world):
    run = DeliveryEpisode(world, constraints=MissionConstraints((), ("mud",)))
    stop_on_mud = world.delivery_stops[2]
    assert stop_on_mud not in run.avoid_cells
    run.delivered_order.append(stop_on_mud)
    assert stop_on_mud in run.avoid_cells
