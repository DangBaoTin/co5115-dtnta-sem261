"""A* and Weighted A* pathfinding on 8-connected grids (Owner: P1)."""

from __future__ import annotations

from collections.abc import Callable

from src.core.grid import Grid
from src.core.result import Budget, Cell, Result


def solve(
    grid: Grid,
    start: Cell,
    goal: Cell,
    seed: int = 0,
    budget: Budget | None = None,
    *,
    w: float = 1.0,
    heuristic: Callable[[Cell, Cell], float] | None = None,
    record_trace: bool = False,
) -> Result:
    """Solve shortest path from ``start`` to ``goal`` using (Weighted) A*."""
    raise NotImplementedError("astar.solve is owned by P1 and not implemented yet.")
