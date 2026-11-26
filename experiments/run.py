"""Benchmark experiment runner outputting standardized CSV rows (Owner: P5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from src.core.result import Budget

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
    seeds: Sequence[int] = DEFAULT_SEEDS,
    budget: Budget | None = None,
    resume: bool = True,
    **kwargs: Any,
) -> Path:
    """Execute algorithms across scenarios and seeds, writing results to CSV."""
    raise NotImplementedError("run_experiments is owned by P5 and not implemented yet.")
