"""Parts A and environment: instance, cost map, twists, slip model."""

import json

import numpy as np
import pytest

from config.settings import GROUP_MEMBERS, PROPOSED_THIRD_TWIST, load_instance, stamp
from environment.cost_map import build_cost_map_numpy, build_cost_map_python
from environment.slip_simulator import simulate_stochastic_step
from environment.temporary_blocks import TemporaryBlockManager
from environment.transitions import WAIT_ACTION, get_legal_actions, is_move_legal
from environment.world import CARDINAL_DIRS, ONE_WAY_TWIST, WIND_TWIST, GridWorld
from oel_instance import make_instance
from part_a.peas import get_part_a_formalisation


@pytest.fixture
def world():
    return GridWorld.from_config()


def test_stamp_names_every_member():
    assert all(str(part) in stamp() for member in GROUP_MEMBERS for part in
               (member.values() if isinstance(member, dict) else member))


def test_both_cost_maps_agree():
    instance, grid = load_instance()
    fast = build_cost_map_numpy(grid, instance["terrain_cost"])
    assert np.array_equal(fast, np.array(build_cost_map_python(grid, instance["terrain_cost"])))


def test_one_way_streets_are_enforced_and_safe(world):
    cell, allowed = next(iter(world.one_way_streets.items()))
    assert not any(is_move_legal(world, cell, d) for d in CARDINAL_DIRS if d != allowed)
    assert world.is_safe_network(world.one_way_streets)


def test_closure_opens_again(world):
    blocks = TemporaryBlockManager(
        grid=world.grid, excluded_cells=set(), duration=5, max_active=1, prob_per_step=1.0, seed=1
    )
    _, closed = blocks.step(0)
    assert blocks.is_blocked(closed[0], at_time=4) and not blocks.is_blocked(closed[0], at_time=5)


def test_slip_rate_matches_the_instance(world):
    world.set_twist(WIND_TWIST, False)
    rng = np.random.default_rng(1)
    cell = next(c for c in map(tuple, np.argwhere(world.grid == 0))
                if len(get_legal_actions(world, c, at_time=0, include_wait=False)) == 4)
    action = CARDINAL_DIRS[0]
    slips = sum(simulate_stochastic_step(world, cell, action, 0, rng).slipped for _ in range(4000))
    assert abs(slips / 4000 - world.slip_probability) < 0.03
    assert not simulate_stochastic_step(world, cell, WAIT_ACTION, 0, rng).slipped


def test_live_changes(world):
    world.set_stop(0, (5, 5) if world.is_traversable((5, 5)) else world.delivery_stops[0])
    with pytest.raises(ValueError):
        world.set_stop(0, world.delivery_stops[1])  # two stops on one cell
    for twist in (WIND_TWIST, ONE_WAY_TWIST, PROPOSED_THIRD_TWIST):
        world.set_twist(twist, False)
        assert twist not in world.twists
    assert not world.wind_active


def test_peas_has_six_justified_properties(world):
    properties = get_part_a_formalisation(world)["environment_classification"]
    assert len(properties) == 6 and all(p["justification"] for p in properties.values())


def test_instance_matches_the_instructor_script():
    """The saved instance is exactly what oel_instance.py makes from our CMS IDs."""
    made, grid = make_instance([cms for _, cms in GROUP_MEMBERS])
    saved, saved_grid = load_instance()
    assert np.array_equal(grid, saved_grid)
    assert all(json.loads(json.dumps(made[key])) == json.loads(json.dumps(saved[key])) for key in made)
