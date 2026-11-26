"""Any-angle geometry helpers, path length, validity, and smoothness (Owner: P2)."""

from __future__ import annotations

from src.core.grid import Grid
from src.core.result import Cell


def line_of_sight(grid: Grid, a: Cell, b: Cell) -> bool:
    """Return ``True`` if the straight segment from ``a`` to ``b`` does not cross any wall."""
    raise NotImplementedError("line_of_sight is owned by P2 and not implemented yet.")


def path_length(path: list[Cell]) -> float:
    """Compute total Euclidean length along consecutive vertices in ``path``."""
    raise NotImplementedError("path_length is owned by P2 and not implemented yet.")


def is_valid_path(grid: Grid, path: list[Cell]) -> bool:
    """Validate that ``path`` stays in bounds, avoids walls, and respects movement/LoS rules."""
    raise NotImplementedError("is_valid_path is owned by P2 and not implemented yet.")


def count_turns(path: list[Cell]) -> int:
    """Count direction changes along ``path``."""
    raise NotImplementedError("count_turns is owned by P2 and not implemented yet.")


def total_turning_angle(path: list[Cell]) -> float:
    """Return total absolute turning angle (in radians) along ``path``."""
    raise NotImplementedError("total_turning_angle is owned by P2 and not implemented yet.")
