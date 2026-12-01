"""Run pathfinding experiments and save one CSV row per case and seed."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from src.core.movingai import load_map, load_scen
from src.core.result import Budget, get_algorithm


DEFAULT_SEEDS: tuple[int, ...] = tuple(range(30))

CSV_COLUMNS: tuple[str, ...] = (
    "algorithm",
    "family",
    "map_name",
    "bucket",
    "case_id",
    "seed",
    "success",
    "valid",
    "length",
    "optimal_length",
    "gap",
    "runtime",
    "nodes_expanded",
    "evaluations",
)


def run_experiments(
    config_path: str | Path,
    output_csv: str | Path,
    *,
    seeds: Sequence[int] | None = None,
    budget: Budget | None = None,
    resume: bool = True,
    **kwargs: Any,
) -> Path:
    """Run one configured solver. Case IDs are zero-based; gap is a percentage."""
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    map_path = config_path.parent / config["map"]
    scen_path = config_path.parent / config["scen"]
    grid = load_map(map_path)
    scenarios = load_scen(scen_path)

    algorithm = config["algorithm"]
    solve = get_algorithm(algorithm)
    case_ids = config["case_ids"]

    if seeds is None:
        seeds = config.get("seeds", DEFAULT_SEEDS)
    seeds = tuple(seeds)

    if budget is None:
        budget = Budget(**config.get("budget", {}))

    params = {**config.get("params", {}), **kwargs}

    # Check all selected scenarios before starting any solver run.
    for case_id in case_ids:
        if type(case_id) is not int or not 0 <= case_id < len(scenarios):
            raise ValueError(f"Unknown case_id: {case_id}")

        case = scenarios[case_id]
        expected_map = (map_path.name, grid.width, grid.height)
        scenario_map = (Path(case.map_name).name, case.map_width, case.map_height)

        if scenario_map != expected_map:
            raise ValueError(f"Scenario {case_id} does not match {map_path.name}")

        if not (grid.is_free(case.start) and grid.is_free(case.goal)):
            raise ValueError(f"Blocked endpoint in scenario {case_id}")

    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Keep the effective settings beside the CSV so resume can detect changes.
    metadata = output.with_name(output.name + ".config.json")
    settings = {
        **config,
        "map": str(map_path.resolve()),
        "scen": str(scen_path.resolve()),
        "budget": asdict(budget),
        "params": params,
        "seeds": list(seeds),
    }
    signature = json.dumps(settings, sort_keys=True, indent=2)

    append = resume and output.exists() and output.stat().st_size > 0
    completed: set[tuple[int, int]] = set()

    if append:
        if not metadata.exists() or metadata.read_text(encoding="utf-8") != signature:
            raise ValueError(
                "Existing CSV belongs to another configuration; choose a new output"
            )

        with output.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(CSV_COLUMNS):
                raise ValueError("Unexpected CSV header")

            for row in reader:
                if None in row or None in row.values():
                    raise ValueError("Incomplete or malformed CSV row")
                completed.add((int(row["case_id"]), int(row["seed"])))

    mode = "a" if append else "w"
    with output.open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)

        if not append:
            metadata.write_text(signature, encoding="utf-8")
            writer.writeheader()

        for case_id in case_ids:
            case = scenarios[case_id]

            for seed in seeds:
                if (case_id, seed) in completed:
                    continue

                result = solve(
                    grid,
                    case.start,
                    case.goal,
                    seed=seed,
                    budget=budget,
                    **params,
                )

                gap = None
                if result.success and case.optimal_length > 0:
                    gap = 100 * (result.length - case.optimal_length) / case.optimal_length

                writer.writerow({
                    "algorithm": algorithm,
                    "family": config["family"],
                    "map_name": case.map_name,
                    "bucket": case.bucket,
                    "case_id": case_id,
                    "seed": seed,
                    "success": result.success,
                    "valid": None,
                    "length": result.length if result.success else None,
                    "optimal_length": case.optimal_length,
                    "gap": gap,
                    "runtime": result.runtime,
                    "nodes_expanded": result.nodes_expanded,
                    "evaluations": result.evaluations,
                })
                stream.flush()
                completed.add((case_id, seed))

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    print(run_experiments(args.config, args.output))