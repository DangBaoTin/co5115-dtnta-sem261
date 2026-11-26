"""Grid representation and 8-connected MovingAI movement rules (Owner: P1)."""

from __future__ import annotations

from src.core.result import Cell


class Grid:
    """2D grid map with 8-connected movement and no corner cutting.

    Coordinates follow MovingAI convention: ``(x, y)`` where ``(0, 0)`` is the
    upper-left cell, ``0 <= x < width``, and ``0 <= y < height``.
    """

    def __init__(self, width: int, height: int, walkable: list[list[bool]]) -> None:
        self.width = width
        self.height = height
        self._walkable = walkable

    @classmethod
    def from_strings(cls, rows: list[str]) -> Grid:
        """Build a ``Grid`` from ASCII rows (``.`` / ``G`` free; ``@`` / ``O`` / ``T`` / ``#`` wall)."""
        raise NotImplementedError("Grid.from_strings is owned by P1 and not implemented yet.")

    def in_bounds(self, cell: Cell) -> bool:
        """Return ``True`` if ``cell`` lies inside ``[0, width) x [0, height)``."""
        raise NotImplementedError("Grid.in_bounds is owned by P1 and not implemented yet.")

    def is_free(self, cell: Cell) -> bool:
        """Return ``True`` if ``cell`` is in bounds and walkable."""
        raise NotImplementedError("Grid.is_free is owned by P1 and not implemented yet.")

    def neighbours(self, cell: Cell) -> list[tuple[Cell, float]]:
        """Return reachable ``(next_cell, step_cost)`` pairs without corner cutting."""
        raise NotImplementedError("Grid.neighbours is owned by P1 and not implemented yet.")
