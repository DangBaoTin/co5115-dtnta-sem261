"""MovingAI ``.map`` and ``.scen`` file parser (Owner: P5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.grid import Grid
from src.core.result import Cell


@dataclass(frozen=True)
class Scenario:
    """Single test case parsed from a MovingAI ``.scen`` file."""

    bucket: int
    map_name: str
    map_width: int
    map_height: int
    start: Cell
    goal: Cell
    optimal_length: float


def load_map(path: str | Path) -> Grid:
    """Load a MovingAI ``.map`` file into a ``Grid``."""
    raise NotImplementedError("load_map is owned by P5 and not implemented yet.")


def load_scen(path: str | Path) -> list[Scenario]:
    """Load all ``Scenario`` entries from a MovingAI ``.scen`` file."""
    raise NotImplementedError("load_scen is owned by P5 and not implemented yet.")
