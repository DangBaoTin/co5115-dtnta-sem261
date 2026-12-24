"""Hybrid ACO-A*: MAX-MIN ACO guided by information computed with A*-style search."""

from __future__ import annotations

import heapq
import math
import random
from time import perf_counter
from typing import Any

import numpy as np

from src.algorithms.aco import DELTA_TO_DIR
from src.algorithms.aco import solve as aco_solve
from src.algorithms.astar import solve as astar_solve
from src.core.grid import DIAGONAL_COST, STRAIGHT_COST, Grid
from src.core.result import Budget, Cell, Result

# A replacement segment must be shorter by more than this to count as an improvement.
_IMPROVEMENT_EPS = 1e-9

# Pheromone bounds used when the caller does not choose them. They repeat the defaults
# of aco.solve, and a test checks that they stay equal.
DEFAULT_TAU_MIN = 0.01
DEFAULT_TAU_MAX = 1.0


def distance_map(grid: Grid, goal: Cell) -> np.ndarray:
    """Exact walking distance from every cell to the goal (a wall-aware hint).

    Runs Dijkstra backwards from the goal over grid.neighbours. The 8-connected
    no-corner-cutting rule is symmetric (a step a -> b is legal iff b -> a is), so the
    distance from the goal equals the distance to the goal.

    Returns:
        Array of shape (height, width) indexed [y, x]. Walls and cells that cannot
        reach the goal hold inf. If the goal itself is blocked or out of bounds, every
        entry is inf.
    """
    width, height = grid.width, grid.height
    # Flat Python list (index = y * width + x): scalar access is faster than ndarray.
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


def _grid_path_length(path: list[Cell]) -> float:
    """Length of a path of adjacent cells (straight step 1, diagonal step sqrt(2))."""
    return math.fsum(
        DIAGONAL_COST if a[0] != b[0] and a[1] != b[1] else STRAIGHT_COST
        for a, b in zip(path, path[1:])
    )


def _remove_cycles(path: list[Cell]) -> list[Cell]:
    """Cut every loop out of a path.

    When a cell shows up again, everything since its first visit is dropped.
    """
    kept: list[Cell] = []
    position: dict[Cell, int] = {}
    for cell in path:
        if cell in position:
            first = position[cell]
            for dropped in kept[first + 1 :]:
                del position[dropped]
            del kept[first + 1 :]
        else:
            position[cell] = len(kept)
            kept.append(cell)
    return kept


def shortcut_segment(
    grid: Grid, path: list[Cell], i: int, j: int
) -> tuple[list[Cell], int]:
    """Try to shorten the part of a path between path[i] and path[j] with A*.

    If A* finds a strictly shorter route between those two cells, it replaces the old
    segment and any loop this creates is removed. Otherwise the input path is returned
    unchanged. The result is always a valid grid path with the same endpoints and
    never longer than the input.

    Returns:
        The (possibly improved) path and the number of nodes A* expanded, which is
        counted even when no improvement is found.
    """
    if not 0 <= i < j < len(path):
        raise ValueError(
            f"Need 0 <= i < j < len(path), got i={i}, j={j}, len(path)={len(path)}"
        )
    segment = path[i : j + 1]
    result = astar_solve(grid, path[i], path[j])
    old_length = _grid_path_length(segment)
    if not result.success or result.length >= old_length - _IMPROVEMENT_EPS:
        return path, result.nodes_expanded
    # result.path includes both endpoints, so it replaces path[i..j] exactly.
    improved = _remove_cycles(path[:i] + result.path + path[j + 1 :])
    return improved, result.nodes_expanded


class AStarRepair:
    """Callable that shortens a path by re-routing random stretches of it with A*.

    It is used as the local-search step of ACO. Each call makes up to 'attempts' tries.
    A try picks a random stretch of at most 'max_span' steps and applies
    shortcut_segment to it. The path never gets longer and stays a valid grid path
    with the same endpoints.

    The random choices come from a private generator seeded with 'seed', so the same
    seed and the same sequence of calls give the same results. The attribute
    nodes_expanded accumulates all A* work done so far, so the caller can add it to
    the cost of the whole solve.
    """

    def __init__(
        self, grid: Grid, seed: int = 0, attempts: int = 3, max_span: int = 30
    ) -> None:
        if attempts < 1:
            raise ValueError(f"attempts must be >= 1, got {attempts}")
        if max_span < 2:
            raise ValueError(
                "max_span must be >= 2 (a one-step stretch cannot be shortened), "
                f"got {max_span}"
            )
        self.grid = grid
        self.attempts = attempts
        self.max_span = max_span
        self.nodes_expanded = 0
        self._rng = random.Random(seed)

    def __call__(self, path: list[Cell]) -> list[Cell]:
        for _ in range(self.attempts):
            size = len(path)
            if size < 3:
                break  # no stretch of two or more steps exists
            i = self._rng.randrange(size - 2)
            j = self._rng.randint(i + 2, min(i + self.max_span, size - 1))
            path, expanded = shortcut_segment(self.grid, path, i, j)
            self.nodes_expanded += expanded
        return path


def seed_pheromone(
    grid: Grid,
    path: list[Cell],
    tau_min: float = DEFAULT_TAU_MIN,
    tau_max: float = DEFAULT_TAU_MAX,
    baseline: float | None = None,
) -> np.ndarray:
    """Build an initial pheromone tensor for ACO that favors the edges of a known path.

    Every edge of the path (in the direction it is walked) gets tau_max and every
    other entry gets the baseline level, so the first ants are pulled towards the path
    but can still leave it. The baseline must be lower than tau_max, because ACO's
    default start is tau_max everywhere, which would make the seed invisible.

    Args:
        baseline: Pheromone on all edges not in the path. If None (the default),
            tau_min is used. Must lie in [tau_min, tau_max].

    Returns:
        Array of shape (height, width, 8) indexed [y, x, direction], with the
        direction order of aco.DELTA_TO_DIR. All values lie in [tau_min, tau_max], so
        ACO leaves them unchanged.

    Raises:
        ValueError: If the bounds or the baseline are invalid, or if the path
            contains a step that is not a legal grid move.
    """
    if not 0.0 < tau_min < tau_max:
        raise ValueError(
            f"Need 0 < tau_min < tau_max, got tau_min={tau_min}, tau_max={tau_max}"
        )
    if baseline is None:
        baseline = tau_min
    if not tau_min <= baseline <= tau_max:
        raise ValueError(f"baseline must lie in [{tau_min}, {tau_max}], got {baseline}")

    tau = np.full((grid.height, grid.width, 8), baseline, dtype=np.float64)
    for a, b in zip(path, path[1:]):
        if b not in dict(grid.neighbours(a)):
            raise ValueError(f"Illegal step {a} -> {b} in seed path")
        tau[a[1], a[0], DELTA_TO_DIR[(b[0] - a[0], b[1] - a[1])]] = tau_max
    return tau


def _polish_path(
    path: list[Cell], repair: AStarRepair, rounds: int, deadline: float | None
) -> list[Cell]:
    """Apply the repair to a path up to 'rounds' times.

    Stops early if the deadline (a perf_counter time) has passed. The result is never
    longer than the input and keeps the same endpoints.
    """
    for _ in range(rounds):
        if deadline is not None and perf_counter() >= deadline:
            break
        path = repair(path)
    return path


def _remaining_budget(budget: Budget | None, elapsed: float) -> Budget | None:
    """The budget left for ACO after 'elapsed' seconds of preparation.

    Returns None if the time limit is already used up. The evaluation limit is
    unchanged because preparation does not run ant walks. A missing budget means the
    default Budget.
    """
    budget = budget if budget is not None else Budget()
    if budget.max_time is None:
        return budget
    left = budget.max_time - elapsed
    if left <= 0.0:
        return None
    return Budget(max_evals=budget.max_evals, max_time=left)


def _run_aco_after_prep(
    grid: Grid,
    start: Cell,
    goal: Cell,
    seed: int,
    budget: Budget | None,
    t0: float,
    prep_nodes: int,
    repair: AStarRepair | None,
    record_trace: bool,
    aco_kwargs: dict[str, Any],
    seed_path: list[Cell] | None = None,
) -> Result:
    """Run ACO on the budget left after preparation and report the whole run as one.

    Preparation (the distance map, the seed path) started at t0 and expanded
    prep_nodes A* nodes. ACO gets only the time that is left, so the total stays
    within the caller's time limit. In the result, the history times are shifted by
    the preparation time, the runtime covers everything since t0, and nodes_expanded
    adds the preparation and the repair's A* work. The evaluations are ACO's ant
    walks. If the time is already gone before ACO can start, a failed result with
    stop_reason max_time is returned.

    Any hint_fn or initial_pheromone the caller wants ACO to use goes in aco_kwargs.
    The repair, if given, is installed as ACO's local search, and its A* time counts
    against ACO's share of the budget.

    If seed_path (a valid path found during preparation) is given, it is a fallback:
    the returned path is the shorter of the seed path and ACO's best, so the result is
    never worse than the seed even if ACO fails or time runs out. The history then
    starts with the seed path, available when preparation ended, followed by only
    those ACO improvements that beat it.
    """
    prep_time = perf_counter() - t0
    remaining = _remaining_budget(budget, prep_time)
    if remaining is None:
        result = Result(
            path=[],
            success=False,
            length=math.inf,
            runtime=prep_time,
            nodes_expanded=0,
            evaluations=0,
            history=[],
            trace=[] if record_trace else None,
            stop_reason="max_time",
        )
    else:
        if repair is not None:
            aco_kwargs = {**aco_kwargs, "local_search_fn": repair}
        result = aco_solve(
            grid, start, goal, seed, remaining, record_trace=record_trace, **aco_kwargs
        )
        result.history = [(time + prep_time, length) for time, length in result.history]
        result.runtime = perf_counter() - t0
    repair_nodes = repair.nodes_expanded if repair is not None else 0
    result.nodes_expanded += prep_nodes + repair_nodes

    if seed_path is not None:
        seed_length = _grid_path_length(seed_path)
        better = [
            (time, length) for time, length in result.history if length < seed_length
        ]
        result.history = [(prep_time, seed_length)] + better
        if not result.success or seed_length < result.length:
            result.path, result.success = list(seed_path), True
            result.length = seed_length
    return result


def _is_trivial(grid: Grid, start: Cell, goal: Cell) -> bool:
    """True if there is no search to do: a blocked start or goal, or start == goal."""
    return not grid.is_free(start) or not grid.is_free(goal) or start == goal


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
    repair_attempts: int = 3,
    repair_max_span: int = 120,
    polish_rounds: int = 100,
    seed_baseline: float | None = None,
    record_trace: bool = False,
    **aco_kwargs: Any,
) -> Result:
    """Find a path from start to goal with ACO enhanced by A*-based components.

    The three components, each of which can be switched off, are a wall-aware hint
    (distance_map used as ACO's hint), pheromone seeding (a weighted A* path used as
    ACO's initial pheromone) and A* repair (AStarRepair used as ACO's local search and
    to polish the seed path). With all three off, this function is exactly aco.solve.

    Args:
        use_wall_aware_hint: Guide the ants with exact walking distances to the goal
            instead of straight-line distance.
        use_pheromone_seeding: Start ACO from the pheromone of a weighted A* path
            found first.
        use_astar_repair: Re-route random stretches of each iteration's best path with
            A*, and, if seeding is also on, of the seed path before ACO starts.
        seed_weight: Weight w >= 1 of the weighted A* used for seeding. The seed path
            is at most w times the optimal length.
        repair_attempts: How many stretches of the path A* repair tries to shorten per
            call (see AStarRepair).
        repair_max_span: The longest stretch, in steps, that A* repair tries to
            shorten (see AStarRepair).
        polish_rounds: With both pheromone seeding and A* repair on, how many times
            the repair is applied to the seed path before ACO starts, which removes
            most of its detours cheaply. Use 0 to keep the raw seed path.
        seed_baseline: Pheromone level of every edge that is not on the seed path (see
            seed_pheromone). None means tau_min, so the seed path stands out as much
            as possible. Setting it to tau_max removes the contrast: ACO then starts
            as if unseeded, and the seed only serves as the fallback answer.
        record_trace: Forwarded to ACO.
        aco_kwargs: Any other aco.solve parameter (alpha, beta, rho, num_ants,
            tau_min, tau_max, ...).

    Raises:
        ValueError: If seed_weight is not a finite number >= 1, if polish_rounds is
            negative, if ACO rejects a parameter, or if a component is switched on
            while the same ACO slot is also given in aco_kwargs.
    """
    t0 = perf_counter()
    if not math.isfinite(seed_weight) or seed_weight < 1.0:
        raise ValueError(f"seed_weight must be a finite number >= 1, got {seed_weight}")
    if polish_rounds < 0:
        raise ValueError(f"polish_rounds must be >= 0, got {polish_rounds}")
    for enabled, slot, flag in (
        (use_wall_aware_hint, "hint_fn", "use_wall_aware_hint"),
        (use_pheromone_seeding, "initial_pheromone", "use_pheromone_seeding"),
        (use_astar_repair, "local_search_fn", "use_astar_repair"),
    ):
        if enabled and slot in aco_kwargs:
            raise ValueError(
                f"{slot} conflicts with {flag}=True; pass one or the other"
            )

    # Nothing to prepare (trivial endpoints) or nothing to add (all components off):
    # plain ACO gives the standard result.
    any_component = use_wall_aware_hint or use_pheromone_seeding or use_astar_repair
    if _is_trivial(grid, start, goal) or not any_component:
        return aco_solve(
            grid, start, goal, seed, budget, record_trace=record_trace, **aco_kwargs
        )

    prep_nodes = 0
    seed_path = None
    repair = None
    if use_astar_repair:
        repair = AStarRepair(grid, seed, repair_attempts, repair_max_span)
    aco_kwargs = dict(aco_kwargs)
    if use_wall_aware_hint:
        hint = distance_map(grid, goal)
        aco_kwargs["hint_fn"] = hint
        # The backward Dijkstra settles every cell that can reach the goal exactly
        # once, so the finite entries are its expansions.
        prep_nodes += int(np.isfinite(hint).sum())
    if use_pheromone_seeding:
        # With an octile heuristic, weighted A* returns a path at most seed_weight
        # times the optimal length.
        found = astar_solve(grid, start, goal, seed, budget, w=seed_weight)
        prep_nodes += found.nodes_expanded
        if found.success:
            seed_path = found.path
            if repair is not None:
                limit = (budget if budget is not None else Budget()).max_time
                deadline = None if limit is None else t0 + limit
                seed_path = _polish_path(seed_path, repair, polish_rounds, deadline)
            tau_min = aco_kwargs.get("tau_min", DEFAULT_TAU_MIN)
            tau_max = aco_kwargs.get("tau_max", DEFAULT_TAU_MAX)
            aco_kwargs["initial_pheromone"] = seed_pheromone(
                grid, seed_path, tau_min, tau_max, seed_baseline
            )

    return _run_aco_after_prep(
        grid,
        start,
        goal,
        seed,
        budget,
        t0,
        prep_nodes,
        repair,
        record_trace,
        aco_kwargs,
        seed_path,
    )
