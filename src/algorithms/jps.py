"""Jump Point Search (JPS) pathfinding on 8-connected grids (Owner: P1, optional)."""

from __future__ import annotations

from src.core.grid import Grid
from src.core.result import Budget, Cell, Result


def solve(
    grid: Grid,
    start: Cell,
    goal: Cell,
    seed: int = 0,
    budget: Budget | None = None,
    *,
    record_trace: bool = False,
) -> Result:
    """Solve shortest path from ``start`` to ``goal`` using Jump Point Search."""
    raise NotImplementedError("jps.solve is owned by P1 and not implemented yet.")
