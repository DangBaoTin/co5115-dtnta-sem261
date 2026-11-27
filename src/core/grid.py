"""Grid representation and 8-connected MovingAI movement rules (Owner: P1)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.core.result import Cell

STRAIGHT_COST: float = 1.0
DIAGONAL_COST: float = math.sqrt(2.0)

FREE_CHARS: frozenset[str] = frozenset({".", "G"})
WALL_CHARS: frozenset[str] = frozenset({"@", "O", "T", "#"})


class Grid:
    """2D grid map with 8-connected movement and no corner cutting.

    Coordinates follow MovingAI convention: ``(x, y)`` where ``(0, 0)`` is the
    upper-left cell, ``0 <= x < width``, and ``0 <= y < height``.
    """

    __slots__ = ("width", "height", "_walkable")

    def __init__(self, width: int, height: int, walkable: Sequence[Sequence[bool]]) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(
                f"Grid dimensions must be positive, got width={width}, height={height}"
            )
        if len(walkable) != height:
            raise ValueError(
                f"Expected {height} rows in walkable, got {len(walkable)}"
            )
        for y, row in enumerate(walkable):
            if len(row) != width:
                raise ValueError(
                    f"Row {y} has length {len(row)}, expected {width}"
                )

        self.width = width
        self.height = height
        self._walkable: tuple[tuple[bool, ...], ...] = tuple(
            tuple(bool(cell) for cell in row) for row in walkable
        )

    @classmethod
    def from_strings(cls, rows: Sequence[str]) -> Grid:
        """Build a ``Grid`` from ASCII rows (``.`` / ``G`` free; ``@`` / ``O`` / ``T`` / ``#`` wall)."""
        cleaned = [row.rstrip("\r\n") for row in rows]
        if not cleaned:
            raise ValueError("Cannot build Grid from an empty sequence of rows")
        width = len(cleaned[0])
        if width == 0:
            raise ValueError("Cannot build Grid from empty row strings")

        walkable: list[list[bool]] = []
        for y, row in enumerate(cleaned):
            if len(row) != width:
                raise ValueError(
                    f"Row {y} has length {len(row)}, expected {width}"
                )
            parsed_row: list[bool] = []
            for x, ch in enumerate(row):
                if ch in FREE_CHARS:
                    parsed_row.append(True)
                elif ch in WALL_CHARS:
                    parsed_row.append(False)
                else:
                    raise ValueError(
                        f"Invalid grid character {ch!r} at ({x}, {y})"
                    )
            walkable.append(parsed_row)

        return cls(width=width, height=len(cleaned), walkable=walkable)

    def in_bounds(self, cell: Cell) -> bool:
        """Return ``True`` if ``cell`` lies inside ``[0, width) x [0, height)``."""
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def is_free(self, cell: Cell) -> bool:
        """Return ``True`` if ``cell`` is in bounds and walkable."""
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height and self._walkable[y][x]

    def neighbours(self, cell: Cell) -> list[tuple[Cell, float]]:
        """Return reachable ``(next_cell, step_cost)`` pairs without corner cutting."""
        if not self.is_free(cell):
            return []

        x, y = cell
        walkable = self._walkable
        width = self.width
        height = self.height

        up = y > 0 and walkable[y - 1][x]
        down = y + 1 < height and walkable[y + 1][x]
        left = x > 0 and walkable[y][x - 1]
        right = x + 1 < width and walkable[y][x + 1]

        result: list[tuple[Cell, float]] = []
        if up:
            result.append(((x, y - 1), STRAIGHT_COST))
        if down:
            result.append(((x, y + 1), STRAIGHT_COST))
        if left:
            result.append(((x - 1, y), STRAIGHT_COST))
        if right:
            result.append(((x + 1, y), STRAIGHT_COST))

        # MovingAI no-corner-cutting: both adjacent cardinal cells must be free.
        if up and left and walkable[y - 1][x - 1]:
            result.append(((x - 1, y - 1), DIAGONAL_COST))
        if up and right and walkable[y - 1][x + 1]:
            result.append(((x + 1, y - 1), DIAGONAL_COST))
        if down and left and walkable[y + 1][x - 1]:
            result.append(((x - 1, y + 1), DIAGONAL_COST))
        if down and right and walkable[y + 1][x + 1]:
            result.append(((x + 1, y + 1), DIAGONAL_COST))

        return result

    def to_strings(self) -> list[str]:
        """Serialize the grid back to ASCII rows (``.`` for free, ``#`` for wall)."""
        return [
            "".join("." if cell else "#" for cell in row)
            for row in self._walkable
        ]

    def __repr__(self) -> str:
        return f"Grid(width={self.width}, height={self.height})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Grid):
            return NotImplemented
        return (
            self.width == other.width
            and self.height == other.height
            and self._walkable == other._walkable
        )
