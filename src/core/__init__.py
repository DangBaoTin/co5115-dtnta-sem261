"""Core grid, geometry, heuristics, benchmark loader, and result interfaces."""

from src.core.grid import Grid
from src.core.result import (
    Budget,
    Cell,
    HistoryEntry,
    Result,
    Solver,
    get_algorithm,
    list_algorithms,
    register_algorithm,
)

__all__ = [
    "Budget",
    "Cell",
    "Grid",
    "HistoryEntry",
    "Result",
    "Solver",
    "get_algorithm",
    "list_algorithms",
    "register_algorithm",
]
