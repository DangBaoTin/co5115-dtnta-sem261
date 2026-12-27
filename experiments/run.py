"""Run configured MovingAI cases and record one CSV row per solver call."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from experiments import repro
from experiments.metrics import ClearanceField
from experiments.worker import run_jobs
from src.core import geometry
from src.core.movingai import load_map, load_scen, validate_scenario
from src.core.result import Budget, Result, get_algorithm


DEFAULT_SEEDS = tuple(range(30))
STOCHASTIC = {"aco", "hybrid_aco_astar"}
ABS_TOL = 1e-6
REL_TOL = 1e-9
CSV_COLUMNS = (
    "algorithm", "family", "map_name", "bucket", "case_id", "seed", "success",
    "valid", "length", "min_clearance", "optimal_length", "gap", "runtime", "nodes_expanded",
    "evaluations", "config_id", "trial_id", "run_id", "max_evals", "max_time",
    "status", "stop_reason", "error", "first_solution_time", "peak_memory_bytes",
    "measurement", "history_file", "repetition", "timing_repetitions",
    "case_group", "width", "height", "movement", "gap_reference", "baseline_matches",
    "map_sha256", "scenario_sha256", "code_id",
)


def _digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".part")
    staging.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def _read_config(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    instances = config["instances"] if "instances" in config else [config]
    solvers = config["solvers"] if "solvers" in config else [config]
    if not instances or not solvers:
        raise ValueError("Configure at least one instance and solver")
    return config, instances, solvers


def _load_instance(directory, specification):
    map_path = directory / specification["map"]
    scen_path = directory / specification.get("scen", specification["map"] + ".scen")
    grid = load_map(map_path)
    scenarios = load_scen(scen_path)
    for case in scenarios:
        validate_scenario(map_path, grid, case)
    if "case_groups" in specification:
        selected = [
            (case_id, group)
            for group, ids in specification["case_groups"].items()
            for case_id in ids
        ]
    else:
        selected = [(case_id, "") for case_id in specification["case_ids"]]
    seen = set()
    cases = []
    for case_id, group in selected:
        if type(case_id) is not int or not 0 <= case_id < len(scenarios):
            raise ValueError(f"{map_path.name}: unknown case_id {case_id!r}")
        if case_id in seen:
            raise ValueError(f"{map_path.name}: duplicate case_id {case_id}")
        seen.add(case_id)
        cases.append((scenarios[case_id], group))
    if not cases:
        raise ValueError(f"{map_path.name}: select at least one case")
    return map_path, scen_path, grid, cases


def check_config(config_path: str | Path) -> list[tuple[str, int, int, int]]:
    """Validate configured dataset pairs and case IDs without invoking solvers."""
    path = Path(config_path)
    _, instances, _ = _read_config(path)
    checked = []
    for instance in instances:
        map_path, _, grid, cases = _load_instance(path.parent, instance)
        checked.append((map_path.name, grid.width, grid.height, len(cases)))
    return checked


def _solver_settings(config, solver, seeds, budget, overrides):
    algorithm = solver["algorithm"]
    stochastic = solver.get("stochastic", algorithm in STOCHASTIC)
    selected_seeds = tuple(seeds if seeds is not None else solver.get(
        "seeds", config.get("seeds", DEFAULT_SEEDS if stochastic else (0,)),
    ))
    if not selected_seeds or any(type(seed) is not int for seed in selected_seeds):
        raise ValueError(f"{algorithm}: seeds must be a nonempty list of integers")
    if len(set(selected_seeds)) != len(selected_seeds):
        raise ValueError(f"{algorithm}: seeds must be distinct")
    repetitions = solver.get("timing_repetitions", config.get("timing_repetitions", 1))
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError(f"{algorithm}: timing_repetitions must be a positive integer")
    if not stochastic and len(selected_seeds) != 1:
        raise ValueError(f"{algorithm}: configure one deterministic seed and use timing_repetitions")
    if stochastic and repetitions != 1:
        raise ValueError(f"{algorithm}: stochastic runs use distinct seeds")
    if config.get("benchmark") == "main" and algorithm in STOCHASTIC and len(selected_seeds) < 30:
        raise ValueError(f"{algorithm}: the main benchmark requires at least 30 seeds")
    effective_budget = budget or Budget(**{**config.get("budget", {}), **solver.get("budget", {})})
    movement = solver.get("movement", "any_angle" if algorithm == "theta_star" else "grid")
    if movement not in {"grid", "any_angle"}:
        raise ValueError(f"{algorithm}: unknown movement model {movement!r}")
    params = {**config.get("params", {}), **solver.get("params", {}), **overrides}
    return algorithm, selected_seeds, repetitions, effective_budget, movement, params


def _close(a, b):
    return math.isclose(a, b, abs_tol=ABS_TOL, rel_tol=REL_TOL)


def _validate_path(grid, case, result, movement):
    path = result.path
    if not path or path[0] != case.start or path[-1] != case.goal:
        raise ValueError("Path endpoints do not match the case")
    if movement == "any_angle":
        if not geometry.is_valid_path(grid, path):
            raise ValueError("Path fails the any-angle line-of-sight check")
        length = geometry.path_length(path)
    else:
        if not all(grid.is_free(cell) for cell in path):
            raise ValueError("Path contains a blocked or out-of-bounds cell")
        costs = []
        for start, goal in zip(path, path[1:]):
            cost = dict(grid.neighbours(start)).get(goal)
            if cost is None:
                raise ValueError("Path contains an invalid grid edge")
            costs.append(cost)
        try:
            length = geometry.path_length(path)
        except NotImplementedError:
            length = math.fsum(costs)
    if not math.isfinite(length) or length < 0 or not _close(length, result.length):
        raise ValueError("Reported length disagrees with recomputed length")
    if case.start == case.goal and not _close(length, 0.0):
        raise ValueError("A same-cell case must have length zero")
    return length


def _fill_result(row, outcome, grid, case, params, output, clearance_field):
    result, elapsed, peak, status, detail = outcome
    row.update(success=False, status=status, runtime=elapsed, peak_memory_bytes=peak, error=detail)
    if status:
        row["stop_reason"] = status
        return
    if not isinstance(result, Result):
        row.update(status="error", stop_reason="error", error="Expected a Result object")
        return
    reason = result.stop_reason or ("solved" if result.success else "no_solution")
    if row["max_time"] is not None and elapsed > row["max_time"] and reason != "max_time":
        row.update(status="timeout", stop_reason="timeout", error="Solver exceeded its time budget")
        return
    row.update(stop_reason=reason, nodes_expanded=result.nodes_expanded, evaluations=result.evaluations)
    if not result.success:
        row["status"] = "timeout" if reason == "max_time" else "failed"
        return
    try:
        length = _validate_path(grid, case, result, row["movement"])
        min_clearance = clearance_field.minimum_clearance(result.path)
        history = [(time, cost) for time, cost in result.history
                   if math.isfinite(time) and math.isfinite(cost) and time >= 0 and cost >= 0]
    except NotImplementedError as exc:
        row.update(status="validation_unavailable", error=str(exc))
        return
    except (ValueError, TypeError, IndexError) as exc:
        row.update(status="invalid_path", valid=False, error=str(exc))
        return
    row.update(valid=True, length=length, min_clearance=min_clearance)
    if row["algorithm"] == "astar" and row["movement"] == "grid" and params.get("w", 1.0) == 1.0:
        row["baseline_matches"] = _close(length, case.optimal_length)
        if not row["baseline_matches"]:
            row.update(status="baseline_mismatch", error=f"Expected {case.optimal_length}; measured {length}")
            return
    row.update(success=True, status="ok", first_solution_time=min(
        (time for time, _ in history), default=elapsed,
    ))
    if case.optimal_length > 0 and case.start != case.goal:
        row["gap"] = 100 * (length - case.optimal_length) / case.optimal_length
    if history:
        relative = Path(output.name + ".history") / (row["run_id"] + ".json")
        _write_json(output.parent / relative, history)
        row["history_file"] = relative.as_posix()


@contextmanager
def _output_lock(output):
    with output.with_name(output.name + ".lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, flock

            flock(stream, LOCK_EX | LOCK_NB)
            yield


def _completed_rows(output):
    completed = set()
    with output.open("r+b") as stream:
        header = stream.readline()
        if not header.endswith(b"\n"):
            if not header:
                return completed
            if header.decode("utf-8", errors="replace").startswith("algorithm,"):
                stream.truncate(0)
                return completed
            raise ValueError("Unrecognized CSV header")
        if next(csv.reader([header.decode("utf-8")])) != list(CSV_COLUMNS):
            raise ValueError("CSV schema differs from this runner; use a separate output file")
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
            values = next(csv.reader([line.decode("utf-8")], strict=True))
            if len(values) != len(CSV_COLUMNS):
                raise ValueError(f"Malformed CSV record at byte {offset}")
            completed.add(values[CSV_COLUMNS.index("run_id")])
    return completed


def run_experiments(
    config_path: str | Path,
    output_csv: str | Path,
    *,
    seeds: Sequence[int] | None = None,
    budget: Budget | None = None,
    resume: bool = True,
    measure_memory: bool = False,
    isolate: bool = True,
    **kwargs: Any,
) -> Path:
    """Run all configured cases. Inline execution is available for injected test solvers."""
    config_path = Path(config_path)
    config, instances, solvers = _read_config(config_path)
    settings = [_solver_settings(config, solver, seeds, budget, kwargs) for solver in solvers]
    callables = [get_algorithm(setting[0]) for setting in settings]
    check_config(config_path)

    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    measurement = "tracemalloc" if measure_memory else "timing"
    code_id = repro.code_revision()
    with _output_lock(output):
        completed = _completed_rows(output) if resume and output.exists() else set()
        append = resume and output.exists() and output.stat().st_size > 0
        environment_path = output.with_name(output.name + ".environment.json")
        _write_json(environment_path, repro.metadata(environment_path, code_id, measurement, append=append))
        with output.open("a" if append else "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
            if not append:
                writer.writeheader()
                stream.flush()
            metadata_dir = output.with_name(output.name + ".configs")
            _write_json(metadata_dir / f"{_digest(config)}.suite.json", config)
            for instance in instances:
                map_path, scen_path, grid, cases = _load_instance(config_path.parent, instance)
                clearance_field = ClearanceField(grid)
                dataset = {
                    "map_name": map_path.name,
                    "family": instance["family"],
                    "map_sha256": hashlib.sha256(map_path.read_bytes()).hexdigest(),
                    "scenario_sha256": hashlib.sha256(scen_path.read_bytes()).hexdigest(),
                }
                for setting, solve in zip(settings, callables):
                    algorithm, solver_seeds, repetitions, limits, movement, params = setting
                    solver_config = {
                        "algorithm": algorithm, "params": params,
                        "budget": asdict(limits), "movement": movement, "isolate": isolate,
                        "timing_repetitions": repetitions,
                    }
                    config_id = _digest(solver_config)
                    _write_json(metadata_dir / f"{config_id}.json", solver_config)
                    rows = []
                    jobs = []
                    for case, group in cases:
                        for seed in solver_seeds:
                            for repetition in range(repetitions):
                                trial_id = _digest([code_id, config_id, dataset, case.case_id, group, seed, repetition])
                                run_id = _digest([trial_id, measurement])
                                if run_id in completed:
                                    continue
                                row = dict(
                                    algorithm=algorithm, family=dataset["family"], map_name=map_path.name,
                                    bucket=case.bucket, case_group=group, case_id=case.case_id, seed=seed,
                                    optimal_length=case.optimal_length, config_id=config_id, trial_id=trial_id,
                                    run_id=run_id, max_evals=limits.max_evals, max_time=limits.max_time,
                                    repetition=repetition, timing_repetitions=repetitions, measurement=measurement,
                                    width=grid.width, height=grid.height, movement=movement,
                                    gap_reference="movingai_8_connected",
                                    code_id=code_id, map_sha256=dataset["map_sha256"],
                                    scenario_sha256=dataset["scenario_sha256"],
                                )
                                rows.append((row, case))
                                jobs.append((case.start, case.goal, seed))
                                completed.add(run_id)
                    with closing(run_jobs(solve, grid, limits, params, measure_memory, jobs, isolate=isolate)) as outcomes:
                        for (row, case), outcome in zip(rows, outcomes, strict=True):
                            _fill_result(row, outcome, grid, case, params, output, clearance_field)
                            row["error"] = " ".join(row["error"].splitlines())
                            row["stop_reason"] = " ".join(row["stop_reason"].splitlines())
                            writer.writerow(row)
                            stream.flush()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--check", action="store_true", help="Validate data without running solvers")
    parser.add_argument("--no-resume", action="store_true", help="Replace the output CSV")
    parser.add_argument("--measure-memory", action="store_true", help="Use tracemalloc in a separate measurement pass")
    args = parser.parse_args()
    if args.check:
        for name, width, height, count in check_config(args.config):
            print(f"{name}: {width}x{height}, {count} selected cases")
        return
    if args.output is None:
        parser.error("specify an output CSV or use --check")
    print(run_experiments(args.config, args.output, resume=not args.no_resume,
                          measure_memory=args.measure_memory))


if __name__ == "__main__":
    main()
