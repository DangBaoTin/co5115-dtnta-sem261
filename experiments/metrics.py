"""Metrics computed from validated experiment paths."""

from __future__ import annotations

import math
from collections.abc import Sequence

from scipy.spatial import cKDTree

from src.core.grid import Grid
from src.core.result import Cell


class ClearanceField:
    """Distance from a path centreline to the nearest wall-cell boundary.

    Blocked cells are unit squares centred on integer grid coordinates. The
    map boundary is treated as a wall as well. A path is sampled at no more
    than ``sample_spacing`` cell units; the returned minimum can therefore
    overestimate the continuous minimum by at most half that spacing.
    """

    def __init__(self, grid: Grid, sample_spacing: float = 0.25) -> None:
        if not math.isfinite(sample_spacing) or sample_spacing <= 0:
            raise ValueError("sample_spacing must be a finite positive number")
        self.sample_spacing = sample_spacing
        walls = [
            (float(x), float(y))
            for y in range(grid.height)
            for x in range(grid.width)
            if not grid.is_free((x, y))
        ]
        walls.extend((float(x), -1.0) for x in range(-1, grid.width + 1))
        walls.extend((float(x), float(grid.height)) for x in range(-1, grid.width + 1))
        walls.extend((-1.0, float(y)) for y in range(grid.height))
        walls.extend((float(grid.width), float(y)) for y in range(grid.height))
        self._walls = walls
        self._tree = cKDTree(walls)

    def _point_clearance(self, x: float, y: float) -> float:
        nearest_centre, _ = self._tree.query((x, y), k=1)
        radius = float(nearest_centre) + math.sqrt(0.5) + 1e-12
        candidates = self._tree.query_ball_point((x, y), radius)
        return min(
            math.hypot(max(abs(x - wx) - 0.5, 0.0), max(abs(y - wy) - 0.5, 0.0))
            for wx, wy in (self._walls[index] for index in candidates)
        )

    def minimum_clearance(self, path: Sequence[Cell]) -> float:
        """Return the sampled minimum wall clearance along a path in cell units."""
        if not path:
            raise ValueError("clearance requires a nonempty path")

        minimum = math.inf
        if len(path) == 1:
            x, y = path[0]
            return self._point_clearance(float(x), float(y))

        for start, goal in zip(path, path[1:]):
            x0, y0 = start
            x1, y1 = goal
            dx = x1 - x0
            dy = y1 - y0
            steps = max(1, math.ceil(math.hypot(dx, dy) / self.sample_spacing))
            for index in range(steps + 1):
                t = index / steps
                minimum = min(
                    minimum,
                    self._point_clearance(x0 + t * dx, y0 + t * dy),
                )
        return minimum
