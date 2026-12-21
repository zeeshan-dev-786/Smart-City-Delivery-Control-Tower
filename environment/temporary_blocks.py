"""Proposed Third Twist: Random Temporary Road Blocks manager.

Design rules (Step 1.2):
1. Eligible cells: Normally traversable road cells (grid == 0) only.
2. Frequency & cap: At most ``max_active`` closures coexist; each step may spawn
   a new closure with probability ``prob_per_step``.
3. Duration: Each closure lasts ``duration`` time steps and then reopens.
4. Excluded cells: Start (depot) and all delivery-stop cells are never blocked.
5. Agent's current cell: Also excluded when spawning a new closure so the agent
   is never trapped inside a newly closed cell.
6. Sensing: Full road-closure status is observable at the start of each step
   (updated in the dynamic layer, triggering replanning if the planned path is affected).
7. Waiting: Waiting in place is a legal action (cost = 1) when waiting for a
   closure to expire is cheaper than taking a detour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class TemporaryBlockManager:
    """Manages active temporary road closures with deterministic expiry times."""

    grid: np.ndarray
    excluded_cells: set[tuple[int, int]]
    duration: int = 5
    max_active: int = 3
    prob_per_step: float = 0.25
    seed: int = 486689
    active_blocks: dict[tuple[int, int], int] = field(default_factory=dict)
    enabled: bool = True

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.set_excluded(self.excluded_cells)

    def set_excluded(self, excluded_cells: set[tuple[int, int]]) -> None:
        """Set the never-closed cells (depot and stops) and rebuild the eligible road cells."""
        self.excluded_cells = excluded_cells
        for cell in excluded_cells:
            self.active_blocks.pop(cell, None)
        road_coords = np.argwhere(self.grid == 0)
        self.eligible_cells: list[tuple[int, int]] = [
            (int(r), int(c))
            for r, c in road_coords
            if (int(r), int(c)) not in self.excluded_cells
        ]

    def step(self, current_time: int, agent_pos: tuple[int, int] | None = None) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Expire finished blocks and optionally spawn a new closure.

        Returns ``(newly_opened, newly_closed)`` cell lists.
        """
        expired = [cell for cell, expiry in self.active_blocks.items() if current_time >= expiry]
        for cell in expired:
            del self.active_blocks[cell]

        newly_closed: list[tuple[int, int]] = []
        if self.enabled and len(self.active_blocks) < self.max_active and self.rng.random() < self.prob_per_step:
            candidates = [
                cell
                for cell in self.eligible_cells
                if cell not in self.active_blocks and cell != agent_pos
            ]
            if candidates:
                chosen = candidates[int(self.rng.integers(0, len(candidates)))]
                self.active_blocks[chosen] = current_time + self.duration
                newly_closed.append(chosen)

        return expired, newly_closed

    def is_blocked(self, cell: tuple[int, int], at_time: int | None = None) -> bool:
        """Return True if ``cell`` is currently blocked (or still blocked at ``at_time``)."""
        if cell not in self.active_blocks:
            return False
        if at_time is None:
            return True
        return at_time < self.active_blocks[cell]

    def snapshot(self) -> frozenset[tuple[tuple[int, int], int]]:
        """Return a hashable snapshot of ``(cell, expiry_time)`` for search states."""
        return frozenset(self.active_blocks.items())

    def reset(self, seed: int | None = None) -> None:
        """Clear all active closures and optionally re-seed the RNG."""
        self.active_blocks.clear()
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
