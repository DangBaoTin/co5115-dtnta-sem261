"""Distance heuristics for grid pathfinding (Owner: P1)."""

from __future__ import annotations

import math
from collections.abc import Callable

from src.core.grid import DIAGONAL_COST, STRAIGHT_COST
from src.core.result import Cell

Heuristic = Callable[[Cell, Cell], float]


def octile(a: Cell, b: Cell) -> float:
    """Octile distance for 8-connected grids (straight=1, diagonal=sqrt(2))."""
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    if dx >= dy:
        return (dx - dy) * STRAIGHT_COST + dy * DIAGONAL_COST
    return (dy - dx) * STRAIGHT_COST + dx * DIAGONAL_COST


def euclidean(a: Cell, b: Cell) -> float:
    """Straight-line Euclidean distance between cells ``a`` and ``b``."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def zero(a: Cell, b: Cell) -> float:
    """Zero heuristic (reduces A* to Dijkstra's algorithm)."""
    return 0.0


HEURISTICS: dict[str, Heuristic] = {
    "octile": octile,
    "euclidean": euclidean,
    "zero": zero,
}
