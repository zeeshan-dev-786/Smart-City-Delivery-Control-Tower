"""Task 1: a small game cut out of the city, a 7 x 7 window around the van and the rival.

The window is the game board: inside the game, neither player may move out of it, so the search
only ever sees 49 cells. The goal does not change: the van still wants its real next stop, so the
evaluation function keeps using the true road distance through the whole city (walls, one-way
streets, wind) to that stop. The OEL Minimax, Alpha-Beta and our 6-feature evaluation run on this
view unchanged.

Why a window centred between the two players: the game is only played when they are at most 5
cells apart (Manhattan), so both always fit in a 7 x 7 box.
"""

from __future__ import annotations

import copy

from environment.world import GridWorld

Cell = tuple[int, int]
WINDOW_SIZE = 7


class WindowWorld(GridWorld):
    """GridWorld view whose moves cannot leave rows r0..r1, columns c0..c1."""

    bounds: tuple[int, int, int, int]
    city: GridWorld

    def inside(self, cell: Cell) -> bool:
        r0, r1, c0, c1 = self.bounds
        return r0 <= cell[0] <= r1 and c0 <= cell[1] <= c1

    def static_move_legal(self, pos: Cell, action: Cell) -> bool:
        nxt = (pos[0] + action[0], pos[1] + action[1])
        return self.inside(nxt) and super().static_move_legal(pos, action)

    def road_distance(self, target: Cell, wind_aware: bool = True) -> dict[Cell, float]:
        return self.city.road_distance(target, wind_aware)  # the goal is still the real stop

    def planning_costs(self, wind_aware: bool = True) -> dict[Cell, float]:
        return self.city.planning_costs(wind_aware)


def window_bounds(world: GridWorld, a: Cell, b: Cell, size: int = WINDOW_SIZE) -> tuple[int, int, int, int]:
    """size x size box centred between a and b, shifted to stay inside the city."""
    half = size // 2
    cr, cc = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
    r0 = min(max(cr - half, 0), world.size - size)
    c0 = min(max(cc - half, 0), world.size - size)
    return r0, r0 + size - 1, c0, c0 + size - 1


def make_window(world: GridWorld, a: Cell, b: Cell, size: int = WINDOW_SIZE) -> WindowWorld:
    view = copy.copy(world)
    view.__class__ = WindowWorld
    view.city = world
    view.bounds = window_bounds(world, a, b, size)
    return view  # type: ignore[return-value]


def fits(world: GridWorld, a: Cell, b: Cell, size: int = WINDOW_SIZE) -> bool:
    r0, r1, c0, c1 = window_bounds(world, a, b, size)
    return all(r0 <= p[0] <= r1 and c0 <= p[1] <= c1 for p in (a, b))
