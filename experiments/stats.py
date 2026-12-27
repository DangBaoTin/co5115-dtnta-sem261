"""Summarize validated benchmark runs and test paired case-level differences."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import stats as scipy_stats

from experiments.repro import environment


@dataclass(frozen=True)
class Trial:
    algorithm: str
    family: str
    map_name: str
    case_id: int
    seed: int
    config_id: str
    code_id: str
    map_sha256: str
    scenario_sha256: str
    run_id: str
    trial_id: str
    repetition: int
    status: str
    measurement: str
    valid_length: float | None
    min_clearance: float | None
    optimal_length: float | None
    baseline_matches: bool
    runtime_s: float | None
    nodes_expanded: float | None
    evaluations: float | None
    peak_memory_bytes: float | None
    max_time_s: float | None
    width: int | None
    height: int | None
    history: Path | None

    @property
    def case_key(self):
        return self.family, self.map_name, self.map_sha256, self.scenario_sha256, self.case_id

    @property
    def solver_key(self):
        return self.algorithm, self.config_id


SUMMARY_METRICS = ("length", "min_clearance", "gap_pct", "runtime_s", "nodes_expanded",
                   "evaluations", "peak_memory_bytes")
SUMMARY_COLUMNS = (
    "family", "algorithm", "config_id", "n_runs", "n_valid", "success_rate",
    "n_cases", "n_timing_attempts",
) + tuple(f"{metric}_{stat}" for metric in SUMMARY_METRICS for stat in ("n", "median", "q1", "q3"))
PAIRED_COLUMNS = (
    "family", "algorithm_a", "config_id_a", "algorithm_b", "config_id_b",
    "n_cases_a", "n_cases_b", "n_pairs", "n_nonzero", "median_difference",
    "statistic", "pvalue", "pvalue_holm",
)
CASE_COLUMNS = (
    "family", "algorithm", "config_id", "map_name", "map_sha256", "scenario_sha256",
    "case_id", "n_runs", "n_valid", "length_median", "min_clearance_median",
    "baseline_length", "gap_pct_median",
)
RUNTIME_STATUSES = {"ok", "failed", "timeout"}


def summarize_distribution(values: Sequence[float]) -> dict:
    """Return sample size, quartiles, mean, and a two-sided 95% Student t interval."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    n = len(finite)
    if not n:
        return dict(n=0, median=None, q1=None, q3=None, iqr=None,
                    mean=None, ci95_low=None, ci95_high=None)
    q1, median, q3 = (float(value) for value in np.percentile(finite, (25, 50, 75)))
    mean = float(np.mean(finite))
    margin = float(scipy_stats.t.ppf(0.975, n - 1) * scipy_stats.sem(finite)) if n > 1 else None
    return dict(n=n, median=median, q1=q1, q3=q3, iqr=q3 - q1, mean=mean,
                ci95_low=mean - margin if margin is not None else None,
                ci95_high=mean + margin if margin is not None else None)


def compare_paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> dict:
    """Test finite pairs in order, rounding path-length differences to six decimals."""
    if len(a) != len(b):
        raise ValueError("Paired samples must have equal lengths")
    differences = np.asarray([
        round(float(x) - float(y), 6)
        for x, y in zip(a, b) if math.isfinite(x) and math.isfinite(y)
    ])
    n_nonzero = int(np.count_nonzero(differences))
    if not len(differences):
        return dict(n_pairs=0, n_nonzero=0, median_difference=None, statistic=None, pvalue=None)
    if n_nonzero:
        result = scipy_stats.wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
        statistic, pvalue = float(result.statistic), float(result.pvalue)
    else:
        statistic, pvalue = 0.0, 1.0
    return dict(n_pairs=len(differences), n_nonzero=n_nonzero,
                median_difference=float(np.median(differences)), statistic=statistic, pvalue=pvalue)


def compare_mann_whitney(a: Sequence[float], b: Sequence[float]) -> dict:
    """Test two independent samples after excluding non-finite observations."""
    x = [value for value in a if math.isfinite(value)]
    y = [value for value in b if math.isfinite(value)]
    if not x or not y:
        return dict(n_a=len(x), n_b=len(y), statistic=None, pvalue=None)
    result = scipy_stats.mannwhitneyu(x, y, alternative="two-sided")
    return dict(n_a=len(x), n_b=len(y), statistic=float(result.statistic), pvalue=float(result.pvalue))


def _number(value):
    if value in (None, ""):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def _flag(value):
    return str(value).strip().lower() in {"true", "1"}


def read_trials(results_csv: str | Path, *, code_id: str | None = None) -> list[Trial]:
    """Read runner rows, optionally selecting a single code revision."""
    path = Path(results_csv).resolve()
    trials = []
    seen_ids = set()
    required = {"algorithm", "family", "map_name", "case_id", "seed", "success", "valid", "length", "runtime"}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing columns {', '.join(sorted(missing))}")
        for row in reader:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("incomplete CSV record")
                if code_id is not None and row.get("code_id", "") != code_id:
                    continue
                run_id = row.get("run_id", "")
                if run_id and run_id in seen_ids:
                    raise ValueError(f"duplicate run_id {run_id}")
                if run_id:
                    seen_ids.add(run_id)
                status = row.get("status") or ("ok" if _flag(row["success"]) else "failed")
                length = _number(row["length"])
                optimal = _number(row.get("optimal_length"))
                valid = status == "ok" and _flag(row["success"]) and _flag(row["valid"])
                if optimal == 0 and length is not None:
                    if math.isclose(length, 0, abs_tol=1e-6):
                        length = 0.0
                    else:
                        valid = False
                history = None
                if row.get("history_file"):
                    history = (path.parent / row["history_file"]).resolve()
                    if not history.is_relative_to(path.parent):
                        raise ValueError("history_file must be relative to the results directory")
                trials.append(Trial(
                    algorithm=row["algorithm"], family=row["family"], map_name=row["map_name"],
                    case_id=int(row["case_id"]), seed=int(row["seed"]), config_id=row.get("config_id", ""),
                    code_id=row.get("code_id", ""), map_sha256=row.get("map_sha256", ""),
                    scenario_sha256=row.get("scenario_sha256", ""), run_id=run_id,
                    trial_id=row.get("trial_id", ""), repetition=int(row.get("repetition") or 0),
                    status=status, measurement=row.get("measurement") or "timing",
                    valid_length=length if valid else None, optimal_length=optimal,
                    min_clearance=_number(row.get("min_clearance")) if valid else None,
                    baseline_matches=_flag(row.get("baseline_matches")),
                    runtime_s=_number(row["runtime"]), nodes_expanded=_number(row.get("nodes_expanded")),
                    evaluations=_number(row.get("evaluations")), peak_memory_bytes=_number(row.get("peak_memory_bytes")),
                    max_time_s=_number(row.get("max_time")), width=int(row["width"]) if row.get("width") else None,
                    height=int(row["height"]) if row.get("height") else None, history=history,
                ))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path.name}:{reader.line_num}: {exc}") from exc
    if code_id is not None and not trials:
        raise ValueError(f"{path.name}: no rows for code_id {code_id}")
    revisions = {trial.code_id for trial in trials}
    if len(revisions) > 1:
        raise ValueError(f"{path.name}: choose one revision with --code-id ({', '.join(sorted(revisions))})")
    return trials


def astar_baselines(trials: Sequence[Trial]) -> dict:
    """Index exact and independently checked A* path lengths by input case."""
    baselines = {}
    for trial in trials:
        if (trial.algorithm != "astar" or not trial.baseline_matches or trial.valid_length is None
                or trial.measurement != "timing" or trial.repetition != 0):
            continue
        previous = baselines.setdefault(trial.case_key, trial.valid_length)
        if not math.isclose(previous, trial.valid_length, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError(f"Inconsistent A* baselines for {trial.map_name}, case {trial.case_id}")
    return baselines


def optimality_gap(trial: Trial, baselines: dict) -> float | None:
    baseline = baselines.get(trial.case_key)
    if trial.valid_length is None or trial.optimal_length == 0 or baseline is None or baseline <= 0:
        return None
    return 100 * (trial.valid_length - baseline) / baseline


def _quartiles(values):
    array = [value for value in values if value is not None and math.isfinite(value)]
    if not array:
        return dict(n=0, median=None, q1=None, q3=None)
    q1, median, q3 = np.percentile(array, (25, 50, 75))
    return dict(n=len(array), median=float(median), q1=float(q1), q3=float(q3))


def build_tables(trials: Sequence[Trial], memory_trials: Sequence[Trial] = ()):
    """Build the main table, case observations and paired tests from runner rows."""
    timing = [trial for trial in trials if trial.measurement == "timing"]
    baselines = astar_baselines(timing)
    memory = {}
    for trial in (*trials, *memory_trials):
        if (trial.measurement == "tracemalloc" and trial.trial_id and trial.peak_memory_bytes is not None
                and trial.status in RUNTIME_STATUSES):
            memory[trial.trial_id] = trial.peak_memory_bytes

    groups = defaultdict(list)
    for trial in timing:
        groups[trial.family, *trial.solver_key].append(trial)

    summary, cases = [], []
    for (family, algorithm, config_id), group in sorted(groups.items()):
        primary = [trial for trial in group if trial.repetition == 0]
        valid = [trial for trial in primary if trial.valid_length is not None]
        case_groups = defaultdict(list)
        for trial in primary:
            case_groups[trial.case_key].append(trial)
        row = dict(family=family, algorithm=algorithm, config_id=config_id, n_runs=len(primary),
                   n_valid=len(valid), success_rate=len(valid) / len(primary) if primary else None,
                   n_cases=len(case_groups), n_timing_attempts=len(group))
        metrics = {
            "length": [trial.valid_length for trial in valid],
            "min_clearance": [trial.min_clearance for trial in valid],
            "gap_pct": [optimality_gap(trial, baselines) for trial in valid],
            "runtime_s": [trial.runtime_s for trial in group if trial.status in RUNTIME_STATUSES],
            "nodes_expanded": [trial.nodes_expanded for trial in valid
                               if algorithm not in {"aco", "hybrid_aco_astar"} or trial.nodes_expanded],
            "evaluations": [trial.evaluations for trial in valid
                            if algorithm in {"aco", "hybrid_aco_astar"} or trial.evaluations],
            "peak_memory_bytes": [memory.get(trial.trial_id) for trial in primary],
        }
        for metric, values in metrics.items():
            row.update({f"{metric}_{key}": value for key, value in _quartiles(values).items()})
        summary.append(row)
        for key, case_group in sorted(case_groups.items()):
            _, name, map_hash, scenario_hash, case_id = key
            lengths = _quartiles(trial.valid_length for trial in case_group)
            cases.append(dict(
                family=family, algorithm=algorithm, config_id=config_id, map_name=name,
                map_sha256=map_hash, scenario_sha256=scenario_hash, case_id=case_id,
                n_runs=len(case_group), n_valid=lengths["n"], length_median=lengths["median"],
                min_clearance_median=_quartiles(trial.min_clearance for trial in case_group)["median"],
                baseline_length=baselines.get(key),
                gap_pct_median=_quartiles(optimality_gap(trial, baselines) for trial in case_group)["median"],
            ))
    return summary, cases, _paired_rows(cases)


def _paired_rows(cases):
    by_family = defaultdict(lambda: defaultdict(dict))
    for row in cases:
        observations = by_family[row["family"]][row["algorithm"], row["config_id"]]
        if row["length_median"] is not None:
            key = tuple(row[field] for field in ("map_name", "map_sha256", "scenario_sha256", "case_id"))
            observations[key] = row["length_median"]
    output = []
    for family, solvers in sorted(by_family.items()):
        rows = []
        for (a, x), (b, y) in combinations(sorted(solvers.items()), 2):
            shared = sorted(x.keys() & y.keys())
            rows.append(dict(family=family, algorithm_a=a[0], config_id_a=a[1],
                             algorithm_b=b[0], config_id_b=b[1], n_cases_a=len(x), n_cases_b=len(y),
                             **compare_paired_wilcoxon([x[key] for key in shared], [y[key] for key in shared])))
        ranked = sorted((row for row in rows if row["pvalue"] is not None), key=lambda row: row["pvalue"])
        previous = 0.0
        for index, row in enumerate(ranked):
            previous = min(1.0, max(previous, (len(ranked) - index) * row["pvalue"]))
            row["pvalue_holm"] = previous
        output.extend(rows)
    return output


def write_table(path: Path, fieldnames, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_report(output_dir, trials, memory_trials=(), *, sources=()):
    directory = Path(output_dir)
    summary, cases, comparisons = build_tables(trials, memory_trials)
    paths = [
        write_table(directory / "main_summary.csv", SUMMARY_COLUMNS, summary),
        write_table(directory / "case_metrics.csv", CASE_COLUMNS, cases),
        write_table(directory / "paired_wilcoxon.csv", PAIRED_COLUMNS, comparisons),
    ]
    metadata = directory / "analysis.json"
    environments = []
    for source in sources:
        artifact = Path(source)
        sidecar = artifact.with_name(artifact.name + ".environment.json")
        environments.append({
            "csv": str(artifact.resolve()),
            "environment": json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else None,
        })
    metadata.write_text(json.dumps({
        "inputs": environments,
        "analysis_environment": environment(),
        "code_ids": sorted({trial.code_id for trial in trials}),
        "baseline_cases": len(astar_baselines(trials)),
        "timing_status_counts": dict(Counter(trial.status for trial in trials if trial.measurement == "timing")),
        "quality_repetition": 0,
        "success_rate_denominator": "all primary timing trials",
        "runtime_statuses": sorted(RUNTIME_STATUSES),
        "gap_reference": "validated unweighted A* on the same 8-connected case",
        "memory_method": "tracemalloc Python allocation peak, matched by trial_id",
        "paired_observation": "median valid path length per case and solver configuration",
        "paired_test": "two-sided Wilcoxon; differences rounded to 6 decimals; Holm within family",
    }, indent=2) + "\n", encoding="utf-8")
    return [*paths, metadata], summary, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--memory-csv", type=Path)
    parser.add_argument("--code-id")
    args = parser.parse_args()
    trials = read_trials(args.results_csv, code_id=args.code_id)
    memory = read_trials(args.memory_csv, code_id=args.code_id) if args.memory_csv else []
    paths, _, _ = write_report(args.output_dir, trials, memory,
                               sources=[path for path in (args.results_csv, args.memory_csv) if path])
    print(f"Wrote {len(paths)} analysis files.")


if __name__ == "__main__":
    main()
