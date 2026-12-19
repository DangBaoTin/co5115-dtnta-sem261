"""Jump Point Search (JPS) pathfinding on 8-connected grids (Owner: P1, optional).

Implements strict no-corner-cutting Jump Point Search (Harabor & Grastien,
2011 / 2014) matching ``Grid.neighbours`` semantics, using iterative straight
and diagonal jumps to avoid recursion-limit issues on large corridors.
"""

from __future__ import annotations

import heapq
import math
from time import perf_counter

from src.core.grid import DIAGONAL_COST, STRAIGHT_COST, Grid
from src.core.heuristics import octile
from src.core.result import Budget, Cell, Result

_ALL_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
)


def _reconstruct_path(came_from: dict[Cell, Cell], goal: Cell) -> tuple[list[Cell], float]:
    """Reconstruct a 1-step grid path by unrolling jump-point segments."""
    jump_points: list[Cell] = [goal]
    cur = goal
    while cur in came_from:
        cur = came_from[cur]
        jump_points.append(cur)
    jump_points.reverse()

    path: list[Cell] = [jump_points[0]]
    step_costs: list[float] = []
    for (x0, y0), (x1, y1) in zip(jump_points, jump_points[1:]):
        dx = (x1 > x0) - (x1 < x0)
        dy = (y1 > y0) - (y1 < y0)
        cost = DIAGONAL_COST if (dx != 0 and dy != 0) else STRAIGHT_COST
        x, y = x0, y0
        while x != x1 or y != y1:
            x += dx
            y += dy
            path.append((x, y))
            step_costs.append(cost)

    return path, math.fsum(step_costs)


def solve(
    grid: Grid,
    start: Cell,
    goal: Cell,
    seed: int = 0,
    budget: Budget | None = None,
    *,
    record_trace: bool = False,
) -> Result:
    """Solve shortest path from ``start`` to ``goal`` using Jump Point Search."""
    t0 = perf_counter()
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

    walkable = grid._walkable
    width = grid.width
    height = grid.height
    gx, gy = goal

    def is_free(x: int, y: int) -> bool:
        return 0 <= x < width and 0 <= y < height and walkable[y][x]

    def pruned_directions(current: Cell, parent: Cell | None) -> list[tuple[int, int]]:
        x, y = current
        dirs: list[tuple[int, int]] = []

        if parent is None:
            for dx, dy in _ALL_DIRECTIONS:
                if dx != 0 and dy != 0:
                    if is_free(x + dx, y) and is_free(x, y + dy) and is_free(x + dx, y + dy):
                        dirs.append((dx, dy))
                elif is_free(x + dx, y + dy):
                    dirs.append((dx, dy))
            return dirs

        px, py = parent
        dx = (x > px) - (x < px)
        dy = (y > py) - (y < py)

        if dx != 0 and dy != 0:
            # Strict no-corner-cutting: diagonal arrivals have no forced neighbors.
            free_x = is_free(x + dx, y)
            free_y = is_free(x, y + dy)
            if free_x:
                dirs.append((dx, 0))
            if free_y:
                dirs.append((0, dy))
            if free_x and free_y and is_free(x + dx, y + dy):
                dirs.append((dx, dy))
        elif dx != 0:
            free_ahead = is_free(x + dx, y)
            if free_ahead:
                dirs.append((dx, 0))
            for s in (-1, 1):
                ny = y + s
                if 0 <= ny < height and not walkable[ny][x - dx] and walkable[ny][x]:
                    # 90-degree forced turn is valid even when ahead is blocked.
                    dirs.append((0, s))
                    if free_ahead and is_free(x + dx, ny):
                        dirs.append((dx, s))
        else:
            free_ahead = is_free(x, y + dy)
            if free_ahead:
                dirs.append((0, dy))
            for s in (-1, 1):
                nx = x + s
                if 0 <= nx < width and not walkable[y - dy][nx] and walkable[y][nx]:
                    # 90-degree forced turn is valid even when ahead is blocked.
                    dirs.append((s, 0))
                    if free_ahead and is_free(nx, y + dy):
                        dirs.append((s, dy))

        return dirs

    def jump_horizontal(x: int, y: int, dx: int) -> Cell | None:
        while True:
            nx = x + dx
            if not (0 <= nx < width and walkable[y][nx]):
                return None
            if nx == gx and y == gy:
                return (nx, y)
            if (
                (y > 0 and not walkable[y - 1][x] and walkable[y - 1][nx])
                or (y + 1 < height and not walkable[y + 1][x] and walkable[y + 1][nx])
            ):
                return (nx, y)
            x = nx

    def jump_vertical(x: int, y: int, dy: int) -> Cell | None:
        while True:
            ny = y + dy
            if not (0 <= ny < height and walkable[ny][x]):
                return None
            if x == gx and ny == gy:
                return (x, ny)
            if (
                (x > 0 and not walkable[y][x - 1] and walkable[ny][x - 1])
                or (x + 1 < width and not walkable[y][x + 1] and walkable[ny][x + 1])
            ):
                return (x, ny)
            y = ny

    def jump_diagonal(x: int, y: int, dx: int, dy: int) -> Cell | None:
        while True:
            nx = x + dx
            ny = y + dy
            if not (
                0 <= nx < width
                and 0 <= ny < height
                and walkable[y][nx]
                and walkable[ny][x]
                and walkable[ny][nx]
            ):
                return None
            if nx == gx and ny == gy:
                return (nx, ny)
            if (
                jump_horizontal(nx, ny, dx) is not None
                or jump_vertical(nx, ny, dy) is not None
            ):
                return (nx, ny)
            x = nx
            y = ny

    h_start = float(octile(start, goal))
    g_score: dict[Cell, float] = {start: 0.0}
    came_from: dict[Cell, Cell] = {}
    closed: set[Cell] = set()
    # Tie-break equal f-scores toward smaller h (larger g, favoring goal), then cell.
    open_heap: list[tuple[float, float, Cell]] = [(h_start, h_start, start)]

    heappush = heapq.heappush
    heappop = heapq.heappop
    inf = math.inf
    nodes_expanded = 0

    while open_heap:
        if deadline is not None and (nodes_expanded & 63) == 0 and perf_counter() >= deadline:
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

        x, y = current
        current_g = g_score[current]
        for dx, dy in pruned_directions(current, came_from.get(current)):
            if dx != 0 and dy != 0:
                jp = jump_diagonal(x, y, dx, dy)
            elif dx != 0:
                jp = jump_horizontal(x, y, dx)
            else:
                jp = jump_vertical(x, y, dy)

            if jp is None or jp in closed:
                continue

            if dx != 0 and dy != 0:
                jump_cost = abs(jp[0] - x) * DIAGONAL_COST
            elif dx != 0:
                jump_cost = abs(jp[0] - x) * STRAIGHT_COST
            else:
                jump_cost = abs(jp[1] - y) * STRAIGHT_COST

            tentative_g = current_g + jump_cost
            if tentative_g < g_score.get(jp, inf):
                g_score[jp] = tentative_g
                came_from[jp] = current
                h_next = float(octile(jp, goal))
                heappush(open_heap, (tentative_g + h_next, h_next, jp))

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
