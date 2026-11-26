"""Core grid, geometry, heuristics, benchmark loader, and result interfaces."""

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
    "HistoryEntry",
    "Result",
    "Solver",
    "get_algorithm",
    "list_algorithms",
    "register_algorithm",
]
