"""Basic Theta* any-angle pathfinding on 2D grids."""

from __future__ import annotations

import heapq
import math
from time import perf_counter

from src.core.geometry import line_of_sight, path_length
from src.core.grid import Grid
from src.core.heuristics import HEURISTICS, Heuristic, euclidean
from src.core.result import Budget, Cell, Result


def _resolve_heuristic(heuristic: Heuristic | str | None) -> Heuristic:
    """Resolve a heuristic callable, registry name, or default (Euclidean)."""
    if heuristic is None:
        return euclidean
    if isinstance(heuristic, str):
        if heuristic not in HEURISTICS:
            available = ", ".join(sorted(HEURISTICS))
            raise ValueError(
                f"Unknown heuristic {heuristic!r}. Available heuristics: [{available}]"
            )
        return HEURISTICS[heuristic]
    if callable(heuristic):
        return heuristic
    raise TypeError(
        f"heuristic must be a callable, string name, or None; got {type(heuristic).__name__}"
    )


def _reconstruct_path(parent: dict[Cell, Cell], goal: Cell) -> list[Cell]:
    """Follow parent pointers from ``goal`` back to the start (whose parent is itself)."""
    path = [goal]
    cur = goal
    while parent[cur] != cur:
        cur = parent[cur]
        path.append(cur)
    path.reverse()
    return path


def solve(
    grid: Grid,
    start: Cell,
    goal: Cell,
    seed: int = 0,
    budget: Budget | None = None,
    *,
    heuristic: Heuristic | str | None = None,
    record_trace: bool = False,
) -> Result:
    """Solve any-angle path from ``start`` to ``goal`` using Basic Theta*.

    ``heuristic`` defaults to Euclidean distance, which never overestimates the
    any-angle distance. Octile can overestimate it and is offered only for the
    ablation. ``nodes_expanded`` counts cells taken from OPEN and expanded.
    ``trace`` (when requested) lists expanded cells in order, as in ``astar``.
    """
    t0 = perf_counter()
    h_fn = _resolve_heuristic(heuristic)
    _ = seed  # Deterministic solver; accepted for Solver contract compatibility.
    trace: list[Cell] | None = [] if record_trace else None

    def finish(path: list[Cell], length: float, expanded: int, reason: str) -> Result:
        elapsed = perf_counter() - t0
        success = bool(path)
        return Result(
            path=path,
            success=success,
            length=length if success else math.inf,
            runtime=elapsed,
            nodes_expanded=expanded,
            evaluations=0,
            history=[(elapsed, length)] if success else [],
            trace=trace,
            stop_reason=reason,
        )

    if not grid.is_free(start) or not grid.is_free(goal):
        return finish([], math.inf, 0, "no_solution")
    if start == goal:
        return finish([start], 0.0, 0, "solved")

    deadline = (
        t0 + budget.max_time
        if (budget is not None and budget.max_time is not None)
        else None
    )

    g_score: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Cell] = {start: start}
    closed: set[Cell] = set()
    h_start = float(h_fn(start, goal))
    # Same tie-break as astar: equal f goes to smaller h, then to the cell.
    open_heap: list[tuple[float, float, Cell]] = [(h_start, h_start, start)]

    heappush = heapq.heappush
    heappop = heapq.heappop
    neighbours = grid.neighbours
    hypot = math.hypot
    inf = math.inf
    nodes_expanded = 0

    while open_heap:
        if deadline is not None and (nodes_expanded & 255) == 0 and perf_counter() >= deadline:
            return finish([], math.inf, nodes_expanded, "max_time")

        _, _, current = heappop(open_heap)
        if current in closed:
            continue

        if current == goal:
            path = _reconstruct_path(parent, goal)
            return finish(path, path_length(path), nodes_expanded, "solved")

        closed.add(current)
        nodes_expanded += 1
        if trace is not None:
            trace.append(current)

        current_g = g_score[current]
        par = parent[current]
        par_g = g_score[par]
        for nxt, step_cost in neighbours(current):
            if nxt in closed:
                continue
            if par != current and line_of_sight(grid, par, nxt):
                # Path 2: straight segment from the parent of current.
                tentative_g = par_g + hypot(nxt[0] - par[0], nxt[1] - par[1])
                new_parent = par
            else:
                # Path 1: the ordinary A* step through current.
                tentative_g = current_g + step_cost
                new_parent = current
            if tentative_g < g_score.get(nxt, inf):
                g_score[nxt] = tentative_g
                parent[nxt] = new_parent
                h_next = float(h_fn(nxt, goal))
                heappush(open_heap, (tentative_g + h_next, h_next, nxt))

    return finish([], math.inf, nodes_expanded, "no_solution")
