"""Shared figure helper: puts the full group stamp on a figure and guarantees it is not cropped."""

from __future__ import annotations

import matplotlib.pyplot as plt

from config.settings import REPORTS_DIR, stamp


def add_stamp(fig: plt.Figure, max_size: float = 9.0) -> None:
    """Print the stamp along the bottom edge, shrinking the font until it fits the figure width."""
    text = fig.text(0.5, 0.008, stamp(), ha="center", va="bottom", fontsize=max_size)
    available = 0.96 * fig.bbox.width
    used = text.get_window_extent(fig.canvas.get_renderer()).width
    if used > available:
        text.set_fontsize(max_size * available / used)


def save_stamped(fig: plt.Figure, filename: str, dpi: int = 150) -> None:
    """Lay the figure out above the stamp line, save it into reports/, and close it."""
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    add_stamp(fig)
    save_figure(fig, filename, dpi)


def save_figure(fig: plt.Figure, filename: str, dpi: int = 150) -> None:
    """Save a figure that already carries the stamp into reports/ and close it."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS_DIR / filename, dpi=dpi)
    plt.close(fig)
