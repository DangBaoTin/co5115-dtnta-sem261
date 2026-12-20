"""Hybrid ACO-A*: MAX-MIN ACO guided by information computed with A*-style search."""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np

from src.core.grid import Grid
from src.core.result import Budget, Cell, Result


def distance_map(grid: Grid, goal: Cell) -> np.ndarray:
    """Exact walking distance from every cell to the goal (a wall-aware hint for the ants).

    Runs Dijkstra backwards from the goal over grid.neighbours. The 8-connected no-corner-cutting rule is symmetric (a step a -> b is legal iff b -> a is), so the distance from the goal equals the distance to the goal.

    Returns:
        Array of shape (height, width) indexed [y, x]. Walls and cells that cannot reach the goal hold inf. If the goal itself is blocked or out of bounds, every entry is inf.
    """
    width, height = grid.width, grid.height
    # Flat Python list (index = y * width + x): scalar access is much faster than ndarray.
    dist = [math.inf] * (width * height)
    if grid.is_free(goal):
        dist[goal[1] * width + goal[0]] = 0.0
        heap: list[tuple[float, Cell]] = [(0.0, goal)]
        while heap:
            d, cell = heapq.heappop(heap)
            if d > dist[cell[1] * width + cell[0]]:
                continue  # stale heap entry; a shorter distance was already settled
            for nxt, step_cost in grid.neighbours(cell):
                idx = nxt[1] * width + nxt[0]
                new_d = d + step_cost
                if new_d < dist[idx]:
                    dist[idx] = new_d
                    heapq.heappush(heap, (new_d, nxt))
    return np.array(dist, dtype=np.float64).reshape(height, width)


def solve(
    grid: Grid,
    start: Cell,
    goal: Cell,
    seed: int = 0,
    budget: Budget | None = None,
    *,
    use_wall_aware_hint: bool = True,
    use_pheromone_seeding: bool = True,
    use_astar_repair: bool = True,
    seed_weight: float = 2.0,
    record_trace: bool = False,
    **aco_kwargs: Any,
) -> Result:
    """Solve pathfinding from ``start`` to ``goal`` using Hybrid ACO-A*."""
    raise NotImplementedError("hybrid_aco_astar.solve is not implemented yet.")
