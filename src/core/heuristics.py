"""Distance heuristics for grid pathfinding (Owner: P1)."""

from __future__ import annotations

from src.core.result import Cell


def octile(a: Cell, b: Cell) -> float:
    """Octile distance for 8-connected grids (straight=1, diagonal=sqrt(2))."""
    raise NotImplementedError("octile is owned by P1 and not implemented yet.")


def euclidean(a: Cell, b: Cell) -> float:
    """Straight-line Euclidean distance between cells ``a`` and ``b``."""
    raise NotImplementedError("euclidean is owned by P1 and not implemented yet.")


def zero(a: Cell, b: Cell) -> float:
    """Zero heuristic (reduces A* to Dijkstra's algorithm)."""
    raise NotImplementedError("zero is owned by P1 and not implemented yet.")
