"""Run cProfile for a single configured solver and case."""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import math
import pstats
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from experiments import repro
from experiments.run import (
    ABS_TOL, REL_TOL, _load_instance, _read_config, _solver_settings, _validate_path, _write_json,
)
from experiments.stats import write_table
from src.core.result import Result, get_algorithm


HOTSPOT_COLUMNS = ("function", "file", "line", "primitive_calls", "total_calls",
                   "self_seconds", "cumulative_seconds", "self_percent")


def profile_case(config_path, output_dir, *, algorithm, map_name=None, case_id=None, seed=None, limit=30):
    """Profile only solver work and export functions sorted by cumulative time."""
    config_path, directory = Path(config_path), Path(output_dir)
    if limit < 1:
        raise ValueError("limit must be positive")
    config, instances, solvers = _read_config(config_path)
    candidates = [
        instance for instance in instances
        if map_name is None or map_name in (Path(instance["map"]).name, Path(instance["map"]).stem)
    ]
    selected_solvers = [solver for solver in solvers if solver["algorithm"] == algorithm]
    if len(candidates) != 1:
        raise ValueError("Select exactly one configured map with --map")
    if len(selected_solvers) != 1:
        raise ValueError("Select exactly one solver configuration for the requested --algorithm")
    map_path, scen_path, grid, cases = _load_instance(config_path.parent, candidates[0])
    if case_id is None:
        case = cases[0][0]
    else:
        case = next((case for case, _ in cases if case.case_id == case_id), None)
        if case is None:
            raise ValueError(f"{map_path.name}: case {case_id} is not selected in the config")
    _, seeds, _, budget, movement, params = _solver_settings(config, selected_solvers[0], None, None, {})
    seed = seeds[0] if seed is None else seed
    solve = get_algorithm(algorithm)

    profiler = cProfile.Profile()
    status, detail, length = "ok", "", None
    started = perf_counter()
    try:
        result = profiler.runcall(solve, grid, case.start, case.goal, seed=seed, budget=budget, **params)
    except Exception as exc:
        elapsed = perf_counter() - started
        status = "not_implemented" if isinstance(exc, NotImplementedError) else "error"
        detail = f"{type(exc).__name__}: {exc}"
    else:
        elapsed = perf_counter() - started
        if not isinstance(result, Result):
            status, detail = "error", "Expected a Result object"
        elif not result.success:
            status, detail = "failed", result.stop_reason or "no_solution"
        else:
            try:
                length = _validate_path(grid, case, result, movement)
            except NotImplementedError as exc:
                status, detail = "validation_unavailable", str(exc)
            except (ValueError, TypeError, IndexError) as exc:
                status, detail = "invalid_path", str(exc)

    matches_movingai = None
    if length is not None and algorithm == "astar" and movement == "grid" and params.get("w", 1) == 1:
        matches_movingai = math.isclose(length, case.optimal_length, rel_tol=REL_TOL, abs_tol=ABS_TOL)
        if not matches_movingai:
            status = "baseline_mismatch"
            detail = f"Expected {case.optimal_length}; measured {length}"

    directory.mkdir(parents=True, exist_ok=True)
    raw_path = directory / "solver.prof"
    profiler.dump_stats(raw_path)
    profile = pstats.Stats(profiler)
    ordered = sorted(profile.stats.items(), key=lambda entry: (-entry[1][3], entry[0]))[:limit]
    hotspots = []
    for (file, line, function), (primitive, total, own, cumulative, _) in ordered:
        path = Path(file)
        source = path.relative_to(repro.ROOT).as_posix() if path.is_relative_to(repro.ROOT) else file
        hotspots.append(dict(function=function, file=source, line=line, primitive_calls=primitive,
                             total_calls=total, self_seconds=own, cumulative_seconds=cumulative,
                             self_percent=100 * own / profile.total_tt if profile.total_tt else None))
    table = write_table(directory / "hotspots.csv", HOTSPOT_COLUMNS, hotspots)
    profile_metadata = directory / "profile.json"
    code_id = repro.code_revision()
    _write_json(profile_metadata, {
        "algorithm": algorithm,
        "map": map_path.name,
        "map_sha256": hashlib.sha256(map_path.read_bytes()).hexdigest(),
        "scenario_sha256": hashlib.sha256(scen_path.read_bytes()).hexdigest(),
        "case_id": case.case_id,
        "start": case.start,
        "goal": case.goal,
        "movement": movement,
        "seed": seed,
        "budget": asdict(budget),
        "params": params,
        "status": status,
        "detail": detail,
        "validated_length": length,
        "expected_movingai_length": case.optimal_length,
        "matches_movingai": matches_movingai,
        "profiled_elapsed_seconds": elapsed,
        "profiled_total_self_seconds": profile.total_tt,
        "configuration": config,
        "code_id": code_id,
        **repro.metadata(profile_metadata, code_id, "cProfile"),
    })
    return raw_path, table, profile_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--map", dest="map_name")
    parser.add_argument("--case-id", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    profile_case(args.config, args.output_dir, algorithm=args.algorithm, map_name=args.map_name,
                 case_id=args.case_id, seed=args.seed, limit=args.limit)
    print("Wrote solver.prof, hotspots.csv and profile.json.")


if __name__ == "__main__":
    main()
