"""MAX-MIN Ant Colony Optimization (ACO) on 2D grids with plug-in slots (Owner: P3)."""

from __future__ import annotations

from typing import Any

from src.core.grid import Grid
from src.core.result import Budget, Cell, Result


def solve(
    grid: Grid,
    start: Cell,
    goal: Cell,
    seed: int = 0,
    budget: Budget | None = None,
    *,
    alpha: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.1,
    num_ants: int = 20,
    hint_fn: Any | None = None,
    initial_pheromone: Any | None = None,
    local_search_fn: Any | None = None,
    record_trace: bool = False,
) -> Result:
    """Solve pathfinding from ``start`` to ``goal`` using MAX-MIN ACO.

    Plug-in slots for Hybrid ACO-A* (P4):
        - ``hint_fn``: optional replaceable heuristic hint function (slot a).
        - ``initial_pheromone``: optional starting pheromone seeding (slot b).
        - ``local_search_fn``: optional improve-best-path step after each round (slot c).
    """
    raise NotImplementedError("aco.solve is owned by P3 and not implemented yet.")
