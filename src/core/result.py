"""Shared solver interface, Budget, Result, and algorithm registry (Section 4.1 ④)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from src.core.grid import Grid

Cell = tuple[int, int]
HistoryEntry = tuple[float, float]


@dataclass(frozen=True)
class Budget:
    """Execution budget shared across all algorithms.

    Attributes:
        max_evals: Maximum number of evaluations (e.g. ant walks for ACO), or
            ``None`` for no evaluation limit.
        max_time: Maximum wall-clock runtime in seconds, or ``None`` for no
            time limit.
    """

    max_evals: int | None = 10_000
    max_time: float | None = 5.0

    def __post_init__(self) -> None:
        if self.max_evals is not None and self.max_evals <= 0:
            raise ValueError(f"max_evals must be > 0, got {self.max_evals}")
        if self.max_time is not None and (not math.isfinite(self.max_time) or self.max_time <= 0):
            raise ValueError(f"max_time must be > 0, got {self.max_time}")


@dataclass
class Result:
    """Standardized return object for every pathfinding algorithm."""

    path: list[Cell] = field(default_factory=list)
    success: bool = False
    length: float = math.inf
    runtime: float = 0.0
    nodes_expanded: int = 0
    evaluations: int = 0
    history: list[HistoryEntry] = field(default_factory=list)
    trace: Any | None = None
    stop_reason: str | None = None


@runtime_checkable
class Solver(Protocol):
    """Common ``solve`` callable contract implemented by every algorithm."""

    def __call__(
        self,
        grid: Grid,
        start: Cell,
        goal: Cell,
        seed: int = 0,
        budget: Budget | None = None,
        **kwargs: Any,
    ) -> Result: ...


_ALGORITHM_REGISTRY: dict[str, Solver] = {}
_defaults_loaded: bool = False


def _ensure_defaults_loaded() -> None:
    """Lazy-load built-in algorithms so they register without circular imports."""
    global _defaults_loaded
    if not _defaults_loaded:
        _defaults_loaded = True
        import src.algorithms  # noqa: F401


def register_algorithm(name: str, solver: Solver) -> None:
    """Register a solver callable under ``name``."""
    _ALGORITHM_REGISTRY[name] = solver


def get_algorithm(name: str) -> Solver:
    """Return the registered solver for ``name``, or raise ``KeyError``."""
    _ensure_defaults_loaded()
    if name not in _ALGORITHM_REGISTRY:
        available = ", ".join(sorted(_ALGORITHM_REGISTRY))
        raise KeyError(
            f"Unknown algorithm {name!r}. Available algorithms: [{available}]"
        )
    return _ALGORITHM_REGISTRY[name]


def list_algorithms() -> list[str]:
    """Return sorted names of all registered algorithms."""
    _ensure_defaults_loaded()
    return sorted(_ALGORITHM_REGISTRY)
