"""Static path visualizations and trace animations for report & video (Owner: P2)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from src.core.grid import Grid
from src.core.result import Cell, Result


def draw_path(
    grid: Grid,
    results: Result | Sequence[Result],
    output_path: str | Path | None = None,
    *,
    title: str | None = None,
) -> None:
    """Render a grid map with one or more ``Result`` paths and explored cells."""
    raise NotImplementedError("draw_path is owned by P2 and not implemented yet.")


def animate_trace(
    grid: Grid,
    result: Result,
    output_path: str | Path,
    *,
    start: Cell | None = None,
    goal: Cell | None = None,
    fps: int = 30,
) -> None:
    """Render an animation (GIF/MP4) from ``result.trace``."""
    raise NotImplementedError("animate_trace is owned by P2 and not implemented yet.")
