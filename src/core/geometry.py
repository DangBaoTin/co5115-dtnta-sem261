"""Any-angle geometry helpers, path length, validity, and smoothness."""

from __future__ import annotations

import math

from src.core.grid import Grid
from src.core.result import Cell


def line_of_sight(grid: Grid, a: Cell, b: Cell) -> bool:
    """Return ``True`` if the straight segment from ``a`` to ``b`` does not cross any wall.

    Walks the cells crossed by the segment between the two cell centres with
    exact integer arithmetic (an Amanatides-Woo traversal), so the cost is
    ``O(|dx| + |dy|)`` and there is no floating-point tolerance.
    """
    if not grid.is_free(a) or not grid.is_free(b):
        return False

    x, y = a
    x1, y1 = b
    dx = x1 - x
    dy = y1 - y
    ax = abs(dx)
    ay = abs(dy)
    sx = 1 if dx > 0 else -1
    sy = 1 if dy > 0 else -1
    is_free = grid.is_free

    # Starting from a cell centre, the segment crosses its i-th vertical grid line
    # at t = (2i + 1) / (2 ax) and its j-th horizontal grid line at
    # t = (2j + 1) / (2 ay). Comparing (2i + 1) * ay with (2j + 1) * ax tells which
    # line comes first; equality means the segment passes exactly through a corner.
    i = 0
    j = 0
    while (x, y) != (x1, y1):
        if ax and ay:
            cross_x = (2 * i + 1) * ay
            cross_y = (2 * j + 1) * ax
        else:
            cross_x = 0 if ax else 1
            cross_y = 0 if ay else 1

        if ax and ay and cross_x == cross_y:
            # Through a grid corner: all four cells around it must be free.
            if not (is_free((x + sx, y)) and is_free((x, y + sy)) and is_free((x + sx, y + sy))):
                return False
            x += sx
            y += sy
            i += 1
            j += 1
        elif cross_x < cross_y:
            x += sx
            i += 1
            if not is_free((x, y)):
                return False
        else:
            y += sy
            j += 1
            if not is_free((x, y)):
                return False
    return True


def path_length(path: list[Cell]) -> float:
    """Compute total Euclidean length along consecutive vertices in ``path``.

    Works for grid paths (every step is 1 or sqrt(2)) and any-angle paths. An
    empty or single-vertex path has length 0.
    """
    return math.fsum(
        math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])
    )


def is_valid_path(grid: Grid, path: list[Cell]) -> bool:
    """Validate that ``path`` stays in bounds, avoids walls, and respects movement/LoS rules.

    Every vertex must be a free cell given as a pair of integers, and every pair
    of consecutive vertices must have line of sight. Any 8-connected grid path
    accepted by ``Grid.neighbours`` is also valid here. An empty path is invalid.
    """
    if not path:
        return False
    for cell in path:
        if (
            len(cell) != 2
            or not all(isinstance(c, int) and not isinstance(c, bool) for c in cell)
            or not grid.is_free(cell)
        ):
            return False
    return all(line_of_sight(grid, a, b) for a, b in zip(path, path[1:]))


def _directions(path: list[Cell]) -> list[tuple[int, int]]:
    """Return the direction vectors of consecutive segments, skipping repeated vertices."""
    return [
        (b[0] - a[0], b[1] - a[1])
        for a, b in zip(path, path[1:])
        if a != b
    ]


def count_turns(path: list[Cell]) -> int:
    """Count direction changes along ``path``.

    Collinear segments in the same direction are not turns, so the cell-by-cell
    path of A* along a straight line has zero turns. Reversing direction counts
    as a turn. The test is exact because coordinates are integers.
    """
    dirs = _directions(path)
    turns = 0
    for (ux, uy), (vx, vy) in zip(dirs, dirs[1:]):
        cross = ux * vy - uy * vx
        dot = ux * vx + uy * vy
        if cross != 0 or dot < 0:
            turns += 1
    return turns


def total_turning_angle(path: list[Cell]) -> float:
    """Return total absolute turning angle (in radians) along ``path``.

    Sums the angle in ``[0, pi]`` between each pair of consecutive segment
    directions. Collinear segments in the same direction contribute zero.
    """
    dirs = _directions(path)
    return math.fsum(
        math.atan2(abs(ux * vy - uy * vx), ux * vx + uy * vy)
        for (ux, uy), (vx, vy) in zip(dirs, dirs[1:])
    )
