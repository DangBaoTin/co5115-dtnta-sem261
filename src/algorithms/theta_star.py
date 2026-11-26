"""Basic Theta* any-angle pathfinding on 2D grids (Owner: P2)."""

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
    """Solve any-angle path from ``start`` to ``goal`` using Basic Theta*."""
    raise NotImplementedError("theta_star.solve is owned by P2 and not implemented yet.")
