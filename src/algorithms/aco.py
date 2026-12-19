"""MAX-MIN Ant Colony Optimization (ACO) on 2D grids with plug-in slots (Owner: P3).

Adapts MAX-MIN Ant System (Stutzle & Hoos 2000; Stutzle & Dorigo 2002) and
Ant Colony System (Dorigo & Gambardella 1997) from TSP to 8-connected MovingAI
2D grids with no corner cutting.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np

from src.core.grid import DIAGONAL_COST, STRAIGHT_COST, Grid
from src.core.heuristics import octile
from src.core.result import Budget, Cell, HistoryEntry, Result

# Direction index -> (dx, dy, step_cost).
# Order matches Grid.neighbours: N, S, W, E, NW, NE, SW, SE.
DIRECTIONS: tuple[tuple[int, int, float], ...] = (
    (0, -1, STRAIGHT_COST),
    (0, 1, STRAIGHT_COST),
    (-1, 0, STRAIGHT_COST),
    (1, 0, STRAIGHT_COST),
    (-1, -1, DIAGONAL_COST),
    (1, -1, DIAGONAL_COST),
    (-1, 1, DIAGONAL_COST),
    (1, 1, DIAGONAL_COST),
)

DELTA_TO_DIR: dict[tuple[int, int], int] = {
    (dx, dy): idx for idx, (dx, dy, _) in enumerate(DIRECTIONS)
}

HintFn = Callable[[Cell, Cell], float] | np.ndarray
LocalSearchFn = Callable[[list[Cell]], list[Cell]]

_HEURISTIC_EPS: float = 0.1
_VALID_DEPOSIT_STRATEGIES: frozenset[str] = frozenset({"iteration_best", "global_best"})


def _is_valid_number(value: object) -> bool:
    """Return True if ``value`` is a finite int/float (excluding bool)."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _validate_params(
    *,
    alpha: float,
    beta: float,
    rho: float,
    num_ants: int,
    tau_min: float,
    tau_max: float,
    q: float,
    max_steps: int | None,
    deposit_strategy: str,
    trace_interval: int,
) -> None:
    """Validate ACO hyperparameters."""
    if not _is_valid_number(alpha) or alpha < 0.0:
        raise ValueError(f"alpha must be finite and >= 0, got {alpha!r}")
    if not _is_valid_number(beta) or beta < 0.0:
        raise ValueError(f"beta must be finite and >= 0, got {beta!r}")
    if not _is_valid_number(rho) or not (0.0 < rho < 1.0):
        raise ValueError(f"rho must be in (0, 1), got {rho!r}")
    if isinstance(num_ants, bool) or not isinstance(num_ants, int) or num_ants <= 0:
        raise ValueError(f"num_ants must be a positive int, got {num_ants!r}")
    if not _is_valid_number(tau_min) or tau_min <= 0.0:
        raise ValueError(f"tau_min must be finite and > 0, got {tau_min!r}")
    if not _is_valid_number(tau_max) or tau_max <= tau_min:
        raise ValueError(
            f"tau_max must be finite and > tau_min ({tau_min}), got {tau_max!r}"
        )
    if not _is_valid_number(q) or q <= 0.0:
        raise ValueError(f"q must be finite and > 0, got {q!r}")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0
    ):
        raise ValueError(f"max_steps must be a positive int or None, got {max_steps!r}")
    if deposit_strategy not in _VALID_DEPOSIT_STRATEGIES:
        allowed = ", ".join(sorted(_VALID_DEPOSIT_STRATEGIES))
        raise ValueError(
            f"deposit_strategy must be one of [{allowed}], got {deposit_strategy!r}"
        )
    if (
        isinstance(trace_interval, bool)
        or not isinstance(trace_interval, int)
        or trace_interval <= 0
    ):
        raise ValueError(
            f"trace_interval must be a positive int, got {trace_interval!r}"
        )


def _compute_path_length(path: list[Cell]) -> float:
    """Compute exact 8-connected grid path length using ``math.fsum``."""
    if len(path) < 2:
        return 0.0
    step_costs = [
        DIAGONAL_COST if a[0] != b[0] and a[1] != b[1] else STRAIGHT_COST
        for a, b in zip(path, path[1:])
    ]
    return math.fsum(step_costs)


def _remove_loops(
    path: list[Cell],
    get_neighbours: Callable[[Cell], list[tuple[Cell, int]]],
) -> list[Cell]:
    """Remove cycles and redundant adjacent detours in O(|path|) time.

    Every jump replaces a subpath ``path[i .. j]`` with a single verified
    8-connected no-corner-cutting grid edge ``(path[i], path[j])``, so validity
    is preserved and length never increases.
    """
    if len(path) <= 2:
        return path

    # Map each cell to its furthest index along the path.
    last_index: dict[Cell, int] = {cell: idx for idx, cell in enumerate(path)}
    cleaned: list[Cell] = [path[0]]
    idx = 0
    end = len(path) - 1

    while idx < end:
        cur = path[idx]
        best_next = idx + 1
        for nb_cell, _ in get_neighbours(cur):
            nb_idx = last_index.get(nb_cell)
            if nb_idx is not None and nb_idx > best_next:
                best_next = nb_idx
        idx = best_next
        cleaned.append(path[idx])

    return cleaned


def _init_pheromone(
    grid: Grid,
    tau_min: float,
    tau_max: float,
    initial_pheromone: np.ndarray | None,
) -> np.ndarray:
    """Create the ``(height, width, 8)`` pheromone tensor indexed ``[y, x, d]``."""
    expected_shape = (grid.height, grid.width, 8)
    if initial_pheromone is None:
        return np.full(expected_shape, tau_max, dtype=np.float64)

    arr = np.asarray(initial_pheromone, dtype=np.float64)
    if arr.shape != expected_shape:
        raise ValueError(
            f"initial_pheromone must have shape {expected_shape}, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("initial_pheromone must contain only finite values")
    return np.clip(arr.copy(), tau_min, tau_max)


def _deposit_pheromone(
    tau: np.ndarray,
    path: list[Cell],
    delta_tau: float,
) -> None:
    """Deposit ``delta_tau`` along every directed edge of ``path``."""
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        dir_idx = DELTA_TO_DIR.get((x1 - x0, y1 - y0))
        if dir_idx is not None:
            tau[y0, x0, dir_idx] += delta_tau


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
    tau_min: float = 0.01,
    tau_max: float = 1.0,
    q: float = 1.0,
    max_steps: int | None = None,
    deposit_strategy: str = "iteration_best",
    hint_fn: HintFn | None = None,
    initial_pheromone: np.ndarray | None = None,
    local_search_fn: LocalSearchFn | None = None,
    record_trace: bool = False,
    trace_interval: int = 1,
) -> Result:
    """Solve pathfinding from ``start`` to ``goal`` using MAX-MIN ACO.

    Plug-in slots for Hybrid ACO-A* (P4):
        - ``hint_fn`` (slot a): optional replaceable distance hint. Either a
          callable ``(cell, goal) -> distance`` (non-negative float, ``inf`` if
          unreachable) or a 2D ``np.ndarray`` of shape ``(height, width)``
          indexed ``[y, x]``. When ``None``, plain ACO uses straight-line
          Euclidean distance to ``goal`` (wall-unaware).
        - ``initial_pheromone`` (slot b): optional pre-seeded ``(height, width, 8)``
          array indexed ``[y, x, dir_idx]``. Copied and clamped to
          ``[tau_min, tau_max]`` without mutating the caller's array.
        - ``local_search_fn`` (slot c): optional ``(path) -> improved_path``
          callable applied to each iteration's best valid path before
          global-best update and pheromone deposit.
    """
    t0 = perf_counter()

    _validate_params(
        alpha=alpha,
        beta=beta,
        rho=rho,
        num_ants=num_ants,
        tau_min=tau_min,
        tau_max=tau_max,
        q=q,
        max_steps=max_steps,
        deposit_strategy=deposit_strategy,
        trace_interval=trace_interval,
    )

    if budget is None:
        budget = Budget()
    if budget.max_evals is None and budget.max_time is None:
        raise ValueError("Budget must specify at least one of max_evals or max_time")

    # Validate hint_fn shape/type early so errors surface even on trivial endpoints.
    hint_array: np.ndarray | None = None
    hint_callable: Callable[[Cell, Cell], float] | None = None
    if hint_fn is not None:
        if isinstance(hint_fn, np.ndarray):
            if hint_fn.shape != (grid.height, grid.width):
                raise ValueError(
                    f"hint_fn array must have shape {(grid.height, grid.width)}, "
                    f"got {hint_fn.shape}"
                )
            hint_array = hint_fn
        elif callable(hint_fn):
            hint_callable = hint_fn
        else:
            raise TypeError(
                "hint_fn must be a callable, a 2D numpy.ndarray, or None; "
                f"got {type(hint_fn).__name__}"
            )

    if local_search_fn is not None and not callable(local_search_fn):
        raise TypeError(
            f"local_search_fn must be callable or None, got {type(local_search_fn).__name__}"
        )

    trace: list[dict[str, Any]] | None = [] if record_trace else None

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

    tau = _init_pheromone(grid, tau_min, tau_max, initial_pheromone)
    rng = np.random.default_rng(seed)

    if max_steps is not None:
        step_limit = max_steps
    else:
        step_limit = min(
            grid.width * grid.height,
            max(2 * (grid.width + grid.height), int(6 * octile(start, goal)), 64),
        )

    deadline = t0 + budget.max_time if budget.max_time is not None else None
    max_evals = budget.max_evals

    gx, gy = goal
    neighbours_cache: dict[Cell, list[tuple[Cell, int]]] = {}
    eta_pow_cache: dict[Cell, float] = {}
    grid_neighbours = grid.neighbours
    hypot = math.hypot
    isfinite = math.isfinite

    def get_neighbours(cell: Cell) -> list[tuple[Cell, int]]:
        cached = neighbours_cache.get(cell)
        if cached is not None:
            return cached
        cx, cy = cell
        entries = [
            (nb, DELTA_TO_DIR[(nb[0] - cx, nb[1] - cy)])
            for nb, _ in grid_neighbours(cell)
        ]
        neighbours_cache[cell] = entries
        return entries

    def get_eta_pow(cell: Cell) -> float:
        if beta == 0.0:
            return 1.0
        cached = eta_pow_cache.get(cell)
        if cached is not None:
            return cached
        cx, cy = cell
        if hint_array is not None:
            dist = float(hint_array[cy, cx])
        elif hint_callable is not None:
            dist = float(hint_callable(cell, goal))
        else:
            dist = hypot(cx - gx, cy - gy)

        if not isfinite(dist) or dist < 0.0:
            val = 0.0
        else:
            val = (1.0 / (dist + _HEURISTIC_EPS)) ** beta
        eta_pow_cache[cell] = val
        return val

    best_path: list[Cell] = []
    best_length: float = math.inf
    history: list[HistoryEntry] = []
    evaluations = 0
    iteration = 0
    stop_reason: str | None = None
    evap_factor = 1.0 - rho

    while True:
        if max_evals is not None and evaluations >= max_evals:
            stop_reason = "max_evals"
            break
        if deadline is not None and perf_counter() >= deadline:
            stop_reason = "max_time"
            break

        iteration += 1
        iter_best_path: list[Cell] | None = None
        iter_best_length: float = math.inf

        ants_this_iter = (
            min(num_ants, max_evals - evaluations)
            if max_evals is not None
            else num_ants
        )

        for _ in range(ants_this_iter):
            if deadline is not None and perf_counter() >= deadline:
                stop_reason = "max_time"
                break

            # --- Single ant walk (1 evaluation) ---
            current = start
            path: list[Cell] = [start]
            visited: set[Cell] = {start}
            timed_out = False

            for step in range(step_limit):
                if (
                    deadline is not None
                    and (step & 63) == 0
                    and perf_counter() >= deadline
                ):
                    timed_out = True
                    break

                cx, cy = current
                candidates: list[Cell] = []
                weights: list[float] = []
                total_weight = 0.0

                for nb_cell, dir_idx in get_neighbours(current):
                    if nb_cell in visited:
                        continue
                    t_val = float(tau[cy, cx, dir_idx])
                    if alpha == 1.0:
                        t_term = t_val
                    elif alpha == 0.0:
                        t_term = 1.0
                    else:
                        t_term = t_val**alpha

                    w = t_term * get_eta_pow(nb_cell)
                    candidates.append(nb_cell)
                    weights.append(w)
                    total_weight += w

                if not candidates:
                    # Ant reached a dead-end with no unvisited free neighbours.
                    break

                if total_weight > 0.0:
                    r = float(rng.random()) * total_weight
                    acc = 0.0
                    chosen = candidates[-1]
                    for nb_cell, w in zip(candidates, weights):
                        acc += w
                        if r <= acc:
                            chosen = nb_cell
                            break
                else:
                    # Fallback when all candidates have zero heuristic weight.
                    chosen = candidates[int(rng.integers(len(candidates)))]

                current = chosen
                path.append(current)
                visited.add(current)

                if current == goal:
                    break

            evaluations += 1

            if timed_out:
                stop_reason = "max_time"
                break

            if current == goal:
                cleaned = _remove_loops(path, get_neighbours)
                cand_len = _compute_path_length(cleaned)
                if cand_len < iter_best_length:
                    iter_best_length = cand_len
                    iter_best_path = cleaned

        # Apply optional local search plug-in (slot c) to iteration-best path.
        if (
            iter_best_path is not None
            and local_search_fn is not None
            and stop_reason is None
        ):
            repaired = local_search_fn(iter_best_path)
            if repaired and repaired[0] == start and repaired[-1] == goal:
                repaired_len = _compute_path_length(repaired)
                if repaired_len <= iter_best_length:
                    iter_best_path = repaired
                    iter_best_length = repaired_len

        # Strict inequality update (Stutzle & Dorigo 2002, Section IV-A).
        if iter_best_path is not None and iter_best_length < best_length:
            best_length = iter_best_length
            best_path = iter_best_path
            history.append((perf_counter() - t0, best_length))

        # MMAS global pheromone update: evaporate, deposit on chosen best, clamp.
        tau *= evap_factor
        if deposit_strategy == "global_best":
            deposit_path = best_path if best_path else None
            deposit_len = best_length
        else:
            deposit_path = iter_best_path if iter_best_path is not None else (
                best_path if best_path else None
            )
            deposit_len = (
                iter_best_length if iter_best_path is not None else best_length
            )

        if deposit_path is not None and deposit_len > 0.0 and isfinite(deposit_len):
            _deposit_pheromone(tau, deposit_path, q / deposit_len)

        np.clip(tau, tau_min, tau_max, out=tau)

        if trace is not None and (iteration % trace_interval == 0):
            trace.append(
                {
                    "iteration": iteration,
                    "evaluations": evaluations,
                    "best_length": best_length,
                    "tau_min": float(tau.min()),
                    "tau_max": float(tau.max()),
                    "pheromone": tau.max(axis=2).astype(np.float32).copy(),
                }
            )

        if stop_reason is not None:
            break

    return Result(
        path=best_path,
        success=bool(best_path),
        length=best_length,
        runtime=perf_counter() - t0,
        nodes_expanded=0,
        evaluations=evaluations,
        history=history,
        trace=trace,
        stop_reason=stop_reason,
    )
