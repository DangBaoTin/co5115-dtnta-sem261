"""A* and Weighted A* pathfinding on 8-connected grids (Owner: P1)."""

from __future__ import annotations

import heapq
import math
from time import perf_counter

from src.core.grid import DIAGONAL_COST, STRAIGHT_COST, Grid
from src.core.heuristics import HEURISTICS, Heuristic, octile
from src.core.result import Budget, Cell, Result


def _resolve_heuristic(heuristic: Heuristic | str | None) -> Heuristic:
    """Resolve a heuristic callable, registry name, or default (octile)."""
    if heuristic is None:
        return octile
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


def _reconstruct_path(came_from: dict[Cell, Cell], goal: Cell) -> tuple[list[Cell], float]:
    """Reconstruct ``[start, ..., goal]`` from parent pointers and compute exact length."""
    path: list[Cell] = [goal]
    cur = goal
    while cur in came_from:
        cur = came_from[cur]
        path.append(cur)
    path.reverse()

    step_costs = [
        DIAGONAL_COST if a[0] != b[0] and a[1] != b[1] else STRAIGHT_COST
        for a, b in zip(path, path[1:])
    ]
    return path, math.fsum(step_costs)


def solve(
    grid: Grid,
    start: Cell,
    goal: Cell,
    seed: int = 0,
    budget: Budget | None = None,
    *,
    w: float = 1.0,
    heuristic: Heuristic | str | None = None,
    record_trace: bool = False,
) -> Result:
    """Solve shortest path from ``start`` to ``goal`` using (Weighted) A*."""
    t0 = perf_counter()

    if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0.0:
        raise ValueError(f"Weight w must be a finite number >= 0, got {w!r}")

    h_fn = _resolve_heuristic(heuristic)
    _ = seed  # Deterministic solver; accepted for Solver contract compatibility.
    trace: list[Cell] | None = [] if record_trace else None

    if not grid.is_free(start) or not grid.is_free(goal):
        return Result(
            path=[],
            success=False,
            length=math.inf,
            runtime=perf_counter() - t0,
            nodes_expanded=0,
            evaluations=0,
            history=[],
            trace=trace,
            stop_reason="no_solution",
        )

    if start == goal:
        elapsed = perf_counter() - t0
        return Result(
            path=[start],
            success=True,
            length=0.0,
            runtime=elapsed,
            nodes_expanded=0,
            evaluations=0,
            history=[(elapsed, 0.0)],
            trace=trace,
            stop_reason="solved",
        )

    deadline = (
        t0 + budget.max_time
        if (budget is not None and budget.max_time is not None)
        else None
    )

    weight = float(w)
    h_start = float(h_fn(start, goal)) if weight > 0.0 else 0.0
    g_score: dict[Cell, float] = {start: 0.0}
    came_from: dict[Cell, Cell] = {}
    closed: set[Cell] = set()
    # Tie-break equal f-scores toward smaller h (larger g, favoring goal), then cell.
    open_heap: list[tuple[float, float, Cell]] = [(weight * h_start, h_start, start)]

    heappush = heapq.heappush
    heappop = heapq.heappop
    neighbours = grid.neighbours
    inf = math.inf
    nodes_expanded = 0

    while open_heap:
        if deadline is not None and (nodes_expanded & 255) == 0 and perf_counter() >= deadline:
            return Result(
                path=[],
                success=False,
                length=math.inf,
                runtime=perf_counter() - t0,
                nodes_expanded=nodes_expanded,
                evaluations=0,
                history=[],
                trace=trace,
                stop_reason="max_time",
            )

        _, _, current = heappop(open_heap)
        if current in closed:
            continue

        if current == goal:
            path, length = _reconstruct_path(came_from, goal)
            elapsed = perf_counter() - t0
            return Result(
                path=path,
                success=True,
                length=length,
                runtime=elapsed,
                nodes_expanded=nodes_expanded,
                evaluations=0,
                history=[(elapsed, length)],
                trace=trace,
                stop_reason="solved",
            )

        closed.add(current)
        nodes_expanded += 1
        if trace is not None:
            trace.append(current)

        current_g = g_score[current]
        for nxt, step_cost in neighbours(current):
            if nxt in closed:
                continue
            tentative_g = current_g + step_cost
            if tentative_g < g_score.get(nxt, inf):
                g_score[nxt] = tentative_g
                came_from[nxt] = current
                h_next = float(h_fn(nxt, goal)) if weight > 0.0 else 0.0
                heappush(open_heap, (tentative_g + weight * h_next, h_next, nxt))

    return Result(
        path=[],
        success=False,
        length=math.inf,
        runtime=perf_counter() - t0,
        nodes_expanded=nodes_expanded,
        evaluations=0,
        history=[],
        trace=trace,
        stop_reason="no_solution",
    )
