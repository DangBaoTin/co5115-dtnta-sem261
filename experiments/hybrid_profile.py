"""Measure what each part of the hybrid costs on the cases of an experiment config.

For every selected case the script times the plain A* search, the distance map, the
weighted A* seed, the polishing of the seed, and the ant walks. It prints two LaTeX
tables for the report: the cases that were measured, and the cost of each part. The
times are medians over a few repeats on one machine, so they show the size of each
cost and not exact values.

Usage:
    uv run python -m experiments.hybrid_profile experiments/configs/hybrid_ablation.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Callable, Sequence

import numpy as np

from experiments.run import _load_instance, _read_config
from src.algorithms import aco, astar
from src.algorithms.hybrid_aco_astar import (
    AStarRepair,
    distance_map,
    seed_pheromone,
)
from src.core import Grid
from src.core.result import Budget, Cell

# The settings of the final hybrid.
SEED_WEIGHT = 2.0
POLISH_ROUNDS = 100
REPAIR_ATTEMPTS = 3
REPAIR_MAX_SPAN = 120
ACO_SETTINGS = {"alpha": 2.0, "beta": 8.0, "rho": 0.05, "num_ants": 20}


def timed(function: Callable[[], object], repeats: int) -> tuple[object, float]:
    """Call the function several times and return the last result and median time."""
    times = []
    result = None
    for _ in range(repeats):
        began = perf_counter()
        result = function()
        times.append(perf_counter() - began)
    return result, median(times)


def gap_percent(length: float, optimal: float) -> float:
    """Gap of a path length to the optimal length, in percent (never below zero)."""
    return max(0.0, 100.0 * (length - optimal) / optimal)


def number(value: float) -> str:
    """Format a value with one decimal below 10 and none above, for table cells.

    Values from 1,000 up get the thousands separator used in the report.
    """
    if value < 10:
        return f"{value:.1f}"
    return f"{value:,.0f}".replace(",", "{,}")


def profile_case(
    grid: Grid,
    start: Cell,
    goal: Cell,
    optimal: float,
    *,
    repeats: int = 3,
    walks: int = 200,
) -> dict:
    """Time each part of the hybrid on one case.

    Args:
        grid: The map.
        start: Start cell.
        goal: Goal cell.
        optimal: Optimal path length of the case.
        repeats: How many times each part is timed; the median is reported.
        walks: Number of ant walks used to estimate the cost of one walk.

    Returns:
        Times in seconds, node counts and path gaps (percent) of each part. The
        per-walk and per-repair-call costs are means over the walks and calls.
    """
    reference, reference_time = timed(
        lambda: astar.solve(grid, start, goal), repeats
    )
    hint, map_time = timed(lambda: distance_map(grid, goal), repeats)
    seed, seed_time = timed(
        lambda: astar.solve(grid, start, goal, w=SEED_WEIGHT), repeats
    )

    def polish():
        repair = AStarRepair(grid, 0, REPAIR_ATTEMPTS, REPAIR_MAX_SPAN)
        path = seed.path
        for _ in range(POLISH_ROUNDS):
            path = repair(path)
        return path, repair.nodes_expanded

    (polished, polish_nodes), polish_time = timed(polish, repeats)
    polished_length = sum(
        np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(polished, polished[1:])
    )
    tau, tau_time = timed(lambda: seed_pheromone(grid, polished), repeats)
    walk_budget = Budget(max_evals=walks, max_time=None)
    run, run_time = timed(
        lambda: aco.solve(
            grid,
            start,
            goal,
            0,
            walk_budget,
            hint_fn=hint,
            initial_pheromone=tau,
            **ACO_SETTINGS,
        ),
        repeats,
    )
    return {
        "optimal": optimal,
        "astar_nodes": reference.nodes_expanded,
        "astar_time": reference_time,
        "map_nodes": int(np.isfinite(hint).sum()),
        "map_time": map_time,
        "seed_nodes": seed.nodes_expanded,
        "seed_time": seed_time,
        "seed_gap": gap_percent(seed.length, optimal),
        "polish_nodes": polish_nodes,
        "polish_time": polish_time,
        "polish_gap": gap_percent(float(polished_length), optimal),
        "repair_call_time": polish_time / POLISH_ROUNDS,
        "tau_time": tau_time,
        "walk_time": run_time / max(run.evaluations, 1),
    }


SETUP_CAPTION = (
    "The cases used to measure the cost. Each map has about 200 to 250 thousand free "
    "cells. The last two columns are for plain A* on the case."
)
COST_CAPTION = (
    "Cost of the preparation, measured on the cases of Table~\\ref{tab:hybrid-setup}. "
    "The seed is the weighted A* path (weight 2). Polishing is 100 repair calls on the "
    "seed. Gaps are to the optimal length."
)


def longtable(spec: str, caption: str, label: str, heading: str, body: str) -> str:
    """Assemble a LaTeX longtable whose header repeats on every page."""
    return (
        f"\\begin{{longtable}}{{{spec}}}\n"
        f"    \\caption{{{caption}}}\\label{{{label}}} \\\\\n"
        f"{heading}    \\endfirsthead\n"
        f"{heading}    \\endhead\n"
        "    \\bottomrule\n    \\endlastfoot\n"
        f"{body}\\end{{longtable}}\n"
    )


def _body(rows: list[dict], cells: Callable[[dict], str]) -> str:
    """Join one line per case, with a rule between maps."""
    lines = []
    previous = None
    for row in rows:
        if previous is not None and row["map"] != previous:
            lines.append("    \\midrule\n")
        previous = row["map"]
        name = row["map"].replace("_", "\\_")
        lines.append(f"    {name} & {row['group']} & {cells(row)} \\\\\n")
    return "".join(lines)


def render_setup_table(rows: list[dict]) -> str:
    """Render the measured cases with the cost of plain A* as a LaTeX longtable."""
    heading = (
        "    \\toprule\n"
        "    Map & Case & Optimal length & Free cells & A* nodes (k) & "
        "A* time (ms) \\\\\n"
        "    \\midrule\n"
    )
    body = _body(
        rows,
        lambda r: (
            f"{r['optimal']:.1f} & {r['free_cells']:,} & ".replace(",", "{,}")
            + f"{number(r['astar_nodes'] / 1000)} & {number(1000 * r['astar_time'])}"
        ),
    )
    return longtable("llrrrr", SETUP_CAPTION, "tab:hybrid-setup", heading, body)


def render_cost_table(rows: list[dict]) -> str:
    """Render the cost of each part of the hybrid as a LaTeX longtable."""
    heading = (
        "    \\toprule\n"
        "    & & \\multicolumn{2}{c}{Distance map} & \\multicolumn{2}{c}{Seed} & "
        "\\multicolumn{3}{c}{Polishing} \\\\\n"
        "    \\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-9}\n"
        "    Map & Case & ms & k nodes & ms & gap (\\%) & ms & k nodes & "
        "gap (\\%) \\\\\n"
        "    \\midrule\n"
    )
    body = _body(
        rows,
        lambda r: (
            f"{number(1000 * r['map_time'])} & {number(r['map_nodes'] / 1000)} & "
            f"{number(1000 * r['seed_time'])} & {r['seed_gap']:.1f} & "
            f"{number(1000 * r['polish_time'])} & "
            f"{number(r['polish_nodes'] / 1000)} & {r['polish_gap']:.1f}"
        ),
    )
    label = "tab:hybrid-cost-measured"
    return longtable("llrrrrrrr", COST_CAPTION, label, heading, body)


def collect(config_path: Path, repeats: int, walks: int) -> list[dict]:
    """Profile every selected case of every instance in the config."""
    _, instances, _ = _read_config(config_path)
    rows = []
    for instance in instances:
        map_path, _, grid, cases = _load_instance(config_path.parent, instance)
        free_cells = sum(
            grid.is_free((x, y)) for y in range(grid.height) for x in range(grid.width)
        )
        for case, group in cases:
            row = profile_case(
                grid,
                case.start,
                case.goal,
                case.optimal_length,
                repeats=repeats,
                walks=walks,
            )
            rows.append(
                {"map": map_path.stem, "group": group, "free_cells": free_cells, **row}
            )
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--walks", type=int, default=200)
    args = parser.parse_args(argv)

    rows = collect(args.config, args.repeats, args.walks)
    print(render_setup_table(rows))
    print(render_cost_table(rows))
    walk = median(row["walk_time"] for row in rows)
    call = median(row["repair_call_time"] for row in rows)
    print(f"% median ant walk {1000 * walk:.2f} ms, repair call {1000 * call:.2f} ms")


if __name__ == "__main__":
    main()
