"""Execute solver calls in a restartable process with a wall-clock watchdog."""

from __future__ import annotations

import multiprocessing
import pickle
import tracemalloc
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter

from src.core.result import Result


def solve_once(solve, grid, start, goal, seed, budget, params, measure_memory):
    if measure_memory:
        tracemalloc.start()
    began = perf_counter()
    try:
        result = solve(grid, start, goal, seed=seed, budget=budget, **params)
        elapsed = perf_counter() - began
        peak = _peak_memory(measure_memory)
        if isinstance(result, Result):
            result = replace(result, trace=None)
        return result, elapsed, peak, "", ""
    except Exception as exc:
        elapsed = perf_counter() - began
        status = "not_implemented" if isinstance(exc, NotImplementedError) else "error"
        return None, elapsed, _peak_memory(measure_memory), status, f"{type(exc).__name__}: {exc}"
    finally:
        if measure_memory:
            tracemalloc.stop()


def _peak_memory(measure_memory):
    return tracemalloc.get_traced_memory()[1] if measure_memory else None


def _serve(connection, solve, grid, budget, params, measure_memory):
    with connection:
        connection.send("ready")
        while True:
            try:
                job = connection.recv()
            except EOFError:
                return
            if job is None:
                return
            start, goal, seed = job
            connection.send(solve_once(
                solve, grid, start, goal, seed, budget, params, measure_memory,
            ))


@contextmanager
def _start_worker(solve, grid, budget, params, measure_memory):
    context = multiprocessing.get_context("spawn")
    connection, child = context.Pipe()
    process = context.Process(
        target=_serve, args=(child, solve, grid, budget, params, measure_memory), daemon=True,
    )
    try:
        process.start()
        child.close()
        if not connection.poll(30) or connection.recv() != "ready":
            raise RuntimeError("Solver worker did not start")
        yield connection
        try:
            connection.send(None)
            process.join(0.1)
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()
        child.close()
        if process.pid is not None:
            if process.is_alive():
                process.kill()
            process.join()
        process.close()


def run_jobs(solve, grid, budget, params, measure_memory, jobs, *, isolate):
    """Yield outcomes in job order, starting a fresh worker after a hard timeout."""
    if not isolate:
        for start, goal, seed in jobs:
            yield solve_once(solve, grid, start, goal, seed, budget, params, measure_memory)
        return

    try:
        pickle.dumps(solve)
    except (pickle.PicklingError, TypeError, AttributeError) as exc:
        for _ in jobs:
            yield None, None, None, "error", f"Isolated solver must be importable: {exc}"
        return

    jobs = iter(jobs)
    job = next(jobs, None)
    while job is not None:
        try:
            with _start_worker(solve, grid, budget, params, measure_memory) as connection:
                while job is not None:
                    began = perf_counter()
                    connection.send(job)
                    timeout = None if budget.max_time is None else budget.max_time + 0.25
                    if not connection.poll(timeout):
                        outcome = (None, perf_counter() - began, None, "timeout", "Solver watchdog expired")
                        break
                    yield connection.recv()
                    job = next(jobs, None)
                else:
                    return
        except (EOFError, OSError, RuntimeError, TypeError, AttributeError) as exc:
            outcome = (None, None, None, "error", f"Solver worker: {type(exc).__name__}: {exc}")
        yield outcome
        job = next(jobs, None)
