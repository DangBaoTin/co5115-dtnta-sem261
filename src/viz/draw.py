"""Static path visualizations and trace animations for report & video."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.core.grid import Grid  # noqa: E402
from src.core.result import Cell, Result  # noqa: E402

PATH_COLORS: tuple[str, ...] = ("#D85A30", "#185FA5", "#1D9E75", "#7F77DD", "#BA7517", "#D4537E")
WALL_RGBA = to_rgba("#3d3d3a")
FREE_RGBA = to_rgba("#ffffff")
START_COLOR = "#0F6E56"
GOAL_COLOR = "#993C1D"


def _map_image(grid: Grid) -> np.ndarray:
    """Return an RGBA image of the map: free cells white, walls dark grey."""
    free = np.array(
        [[grid.is_free((x, y)) for x in range(grid.width)] for y in range(grid.height)],
        dtype=bool,
    )
    image = np.empty((grid.height, grid.width, 4), dtype=float)
    image[free] = FREE_RGBA
    image[~free] = WALL_RGBA
    return image


def _new_axes(grid: Grid, title: str | None):
    """Create a figure sized to the map's aspect ratio with the map drawn on it."""
    longest = max(grid.width, grid.height)
    scale = 7.0 / longest
    fig, ax = plt.subplots(
        figsize=(max(3.0, grid.width * scale + 0.6), max(2.5, grid.height * scale + 0.8)),
        dpi=120,
    )
    ax.imshow(
        _map_image(grid),
        extent=(0, grid.width, grid.height, 0),
        interpolation="nearest",
        zorder=0,
    )
    if longest <= 40:
        ax.set_xticks(np.arange(0, grid.width + 1), minor=True)
        ax.set_yticks(np.arange(0, grid.height + 1), minor=True)
        ax.grid(which="minor", color="#d3d1c7", linewidth=0.4)
        ax.tick_params(which="minor", length=0)
    ax.set_xlim(0, grid.width)
    ax.set_ylim(grid.height, 0)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if title:
        ax.set_title(title, fontsize=11)
    return fig, ax


def _explored_cells(trace) -> list[Cell]:
    """Return expanded cells from a ``list[Cell]`` trace, or ``[]`` for other formats."""
    if not trace:
        return []
    first = trace[0]
    if isinstance(first, tuple) and len(first) == 2 and all(isinstance(v, int) for v in first):
        return list(trace)
    return []


def _overlay(grid: Grid, cells: Sequence[Cell], color: str, alpha: float) -> np.ndarray:
    """Return an RGBA overlay with ``cells`` tinted in ``color``."""
    overlay = np.zeros((grid.height, grid.width, 4), dtype=float)
    if cells:
        xs = np.fromiter((c[0] for c in cells), dtype=int, count=len(cells))
        ys = np.fromiter((c[1] for c in cells), dtype=int, count=len(cells))
        overlay[ys, xs] = to_rgba(color, alpha)
    return overlay


def _centres(path: Sequence[Cell]) -> tuple[list[float], list[float]]:
    return [c[0] + 0.5 for c in path], [c[1] + 0.5 for c in path]


def _draw_endpoints(ax, start: Cell | None, goal: Cell | None, size: float) -> None:
    for cell, color, text in ((start, START_COLOR, "S"), (goal, GOAL_COLOR, "G")):
        if cell is None:
            continue
        ax.scatter([cell[0] + 0.5], [cell[1] + 0.5], s=size, color=color, zorder=5,
                   edgecolors="white", linewidths=1.0)
        if size >= 80:
            ax.text(cell[0] + 0.5, cell[1] + 0.5, text, color="white", fontsize=8,
                    ha="center", va="center", zorder=6, fontweight="bold")


def _marker_size(grid: Grid) -> float:
    return float(np.clip(9000.0 / max(grid.width, grid.height) ** 1.3, 45.0, 160.0))


def _is_any_angle(path: Sequence[Cell]) -> bool:
    """True when some consecutive waypoints are not adjacent cells (a Theta*-style path)."""
    return any(max(abs(b[0] - a[0]), abs(b[1] - a[1])) > 1 for a, b in zip(path, path[1:]))


def draw_path(
    grid: Grid,
    results: Result | Sequence[Result],
    output_path: str | Path | None = None,
    *,
    title: str | None = None,
    labels: Sequence[str] | None = None,
    show_explored: bool = True,
):
    """Render a grid map with one or more ``Result`` paths and explored cells.

    Each result gets its own colour. Expanded cells (a ``list[Cell]`` trace) are
    tinted in that colour; pass ``show_explored=False`` to draw paths only.
    Waypoints are marked when a path has few vertices (Theta*), so any-angle
    segments are easy to see. ``labels`` names the paths in the legend; by
    default each label is the path length.

    Saves to ``output_path`` (format from the suffix, e.g. ``.png`` or ``.pdf``)
    and closes the figure. With no ``output_path`` the figure is returned open.
    """
    items = [results] if isinstance(results, Result) else list(results)
    if labels is not None and len(labels) != len(items):
        raise ValueError(f"Expected {len(items)} labels, got {len(labels)}")

    fig, ax = _new_axes(grid, title)

    if show_explored:
        for i, result in enumerate(items):
            explored = _explored_cells(result.trace)
            if explored:
                ax.imshow(
                    _overlay(grid, explored, PATH_COLORS[i % len(PATH_COLORS)], 0.28),
                    extent=(0, grid.width, grid.height, 0),
                    interpolation="nearest",
                    zorder=1,
                )

    start = goal = None
    for i, result in enumerate(items):
        if not result.path:
            continue
        color = PATH_COLORS[i % len(PATH_COLORS)]
        label = labels[i] if labels is not None else f"length {result.length:.3f}"
        xs, ys = _centres(result.path)
        # Later paths are drawn thinner on top, so identical segments stay visible.
        width = max(1.2, 3.6 - 1.2 * i)
        ax.plot(xs, ys, color=color, linewidth=width, solid_joinstyle="round",
                zorder=3 + i, label=label)
        if _is_any_angle(result.path):
            ax.scatter(xs[1:-1], ys[1:-1], s=max(10.0, 4.0 * width ** 2), color=color,
                       zorder=3 + i)
        start = start or result.path[0]
        goal = goal or result.path[-1]

    _draw_endpoints(ax, start, goal, _marker_size(grid))
    if any(result.path for result in items):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), borderaxespad=2.0,
                  ncol=min(3, len(items)), fontsize=8, frameon=False)
    fig.tight_layout()

    if output_path is None:
        return fig
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return None


def _frame_slices(count: int, max_frames: int) -> list[int]:
    """Return cumulative trace indices at which to draw frames."""
    if count <= max_frames:
        return list(range(1, count + 1))
    return [round(count * (k + 1) / max_frames) for k in range(max_frames)]


def animate_trace(
    grid: Grid,
    result: Result,
    output_path: str | Path,
    *,
    start: Cell | None = None,
    goal: Cell | None = None,
    fps: int = 30,
    max_frames: int = 300,
    hold_frames: int | None = None,
    title: str | None = None,
) -> None:
    """Render an animation (GIF/MP4) from ``result.trace``.

    A ``list[Cell]`` trace grows the explored region step by step, highlighting
    the newest cells; a ``list[list[Cell]]`` trace shows one path per frame.
    Long traces are sampled down to ``max_frames`` frames. The final path is
    then held for ``hold_frames`` frames (default: one second).

    The suffix of ``output_path`` picks the writer: ``.gif`` uses Pillow,
    ``.mp4`` needs ffmpeg on the PATH.
    """
    trace = result.trace
    if not trace:
        raise ValueError("result.trace is empty; run the solver with record_trace=True")
    if fps <= 0 or max_frames <= 0:
        raise ValueError("fps and max_frames must be positive")
    output = Path(output_path)
    suffix = output.suffix.lower()
    if suffix not in {".gif", ".mp4"}:
        raise ValueError(f"Unsupported animation format {suffix!r}; use .gif or .mp4")

    if start is None and result.path:
        start = result.path[0]
    if goal is None and result.path:
        goal = result.path[-1]
    hold = fps if hold_frames is None else max(0, hold_frames)

    fig, ax = _new_axes(grid, title)
    extent = (0, grid.width, grid.height, 0)
    explored_layer = ax.imshow(np.zeros((grid.height, grid.width, 4)), extent=extent,
                               interpolation="nearest", zorder=1)
    (frame_line,) = ax.plot([], [], color=PATH_COLORS[1], linewidth=1.6, zorder=3)
    (final_line,) = ax.plot([], [], color=PATH_COLORS[0], linewidth=2.4, zorder=4)
    _draw_endpoints(ax, start, goal, _marker_size(grid))
    caption = ax.text(0.01, 0.99, "", transform=ax.transAxes, fontsize=8, va="top",
                      ha="left", color="#2C2C2A",
                      bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 2})
    fig.tight_layout()

    explored = _explored_cells(trace)
    if explored:
        cuts = _frame_slices(len(explored), max_frames)
        seen = np.zeros((grid.height, grid.width, 4), dtype=float)
        seen_rgba = to_rgba(PATH_COLORS[2], 0.30)
        fresh_rgba = to_rgba(PATH_COLORS[3], 0.85)
        state = {"done": 0, "previous": []}

        def update(frame: int):
            if frame < len(cuts):
                for x, y in state["previous"]:
                    seen[y, x] = seen_rgba
                new = explored[state["done"]:cuts[frame]]
                for x, y in new:
                    seen[y, x] = fresh_rgba
                state["previous"] = new
                state["done"] = cuts[frame]
                explored_layer.set_data(seen)
                caption.set_text(f"expanded {state['done']}")
            elif frame == len(cuts):
                for x, y in state["previous"]:
                    seen[y, x] = seen_rgba
                explored_layer.set_data(seen)
                if result.path:
                    final_line.set_data(*_centres(result.path))
                    caption.set_text(f"expanded {len(explored)} · length {result.length:.3f}")
            return explored_layer, final_line, caption

        total = len(cuts) + 1 + hold
    else:
        paths = [p for p in trace if p]
        cuts = _frame_slices(len(paths), max_frames)

        def update(frame: int):
            if frame < len(cuts):
                idx = cuts[frame] - 1
                frame_line.set_data(*_centres(paths[idx]))
                caption.set_text(f"frame {idx + 1} of {len(paths)}")
            elif frame == len(cuts) and result.path:
                frame_line.set_data([], [])
                final_line.set_data(*_centres(result.path))
                caption.set_text(f"final · length {result.length:.3f}")
            return frame_line, final_line, caption

        total = len(cuts) + 1 + hold

    anim = animation.FuncAnimation(fig, update, frames=total, interval=1000 / fps, blit=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".gif":
        writer = animation.PillowWriter(fps=fps)
    else:
        if not animation.FFMpegWriter.isAvailable():
            plt.close(fig)
            raise RuntimeError("MP4 output needs ffmpeg on the PATH; use a .gif path instead")
        writer = animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"])
    try:
        anim.save(output, writer=writer)
    finally:
        plt.close(fig)
