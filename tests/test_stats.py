"""Known-answer tests for benchmark statistics and paired aggregation."""

import csv
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.run import CSV_COLUMNS
from experiments.stats import (
    build_tables,
    compare_mann_whitney,
    compare_paired_wilcoxon,
    read_trials,
    summarize_distribution,
    write_table,
)


class TestStats(unittest.TestCase):
    def test_distribution_excludes_nonfinite_values(self):
        result = summarize_distribution([4, 1, 3, 2, math.inf, math.nan])
        self.assertEqual((result["n"], result["median"], result["q1"], result["q3"]), (4, 2.5, 1.75, 3.25))
        self.assertEqual((result["mean"], result["iqr"]), (2.5, 1.5))
        self.assertAlmostEqual(result["ci95_high"] + result["ci95_low"], 5.0)
        self.assertIsNone(summarize_distribution([2.0])["ci95_low"])
        self.assertIsNone(summarize_distribution([])["mean"])

    def test_wilcoxon_keeps_only_finite_pairs(self):
        result = compare_paired_wilcoxon([1, 2, 3, 4, math.inf], [2, 3, 4, 5, 6])
        self.assertEqual((result["n_pairs"], result["n_nonzero"], result["median_difference"]), (4, 4, -1.0))
        self.assertAlmostEqual(result["pvalue"], 0.125)
        self.assertEqual(compare_paired_wilcoxon([1, 2], [1, 2])["pvalue"], 1.0)
        self.assertIsNone(compare_paired_wilcoxon([], [])["pvalue"])
        with self.assertRaises(ValueError):
            compare_paired_wilcoxon([1], [])

    def test_independent_mann_whitney(self):
        result = compare_mann_whitney([1, 2, 3, math.nan], [4, 5, 6])
        self.assertEqual((result["n_a"], result["n_b"], result["statistic"]), (3, 3, 0.0))
        self.assertAlmostEqual(result["pvalue"], 0.1)

    def test_table_counts_failures_and_uses_validated_astar(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            rows = []

            def add(algorithm, case_id, length, **fields):
                index = len(rows)
                rows.append(dict(
                    algorithm=algorithm, family="random", map_name="random512-10-1.map",
                    case_id=case_id, seed=index, success=length is not None, valid=length is not None,
                    length=length, optimal_length=0 if case_id == 1 else 10, runtime=0.1,
                    status="ok" if length is not None else "timeout", config_id=algorithm,
                    code_id="fixture", run_id=f"run{index}", trial_id=f"trial{index}",
                    **fields,
                ))

            add("astar", 0, 10, baseline_matches=True)
            add("astar", 1, 0, baseline_matches=True)
            add("aco", 0, 12, gap=999)
            add("aco", 0, 14)
            add("aco", 0, None)
            add("aco", 0, 70, repetition=1)
            add("aco", 1, 0)
            add("aco", 2, 16)
            add("theta_star", 0, 8)
            add("theta_star", 1, 1)
            timing = write_table(directory / "runs.csv", CSV_COLUMNS, rows)
            memory_row = {**rows[2], "run_id": "memory", "measurement": "tracemalloc", "peak_memory_bytes": 2048}
            memory = write_table(directory / "memory.csv", CSV_COLUMNS, [memory_row])

            main, cases, tests = build_tables(read_trials(timing), read_trials(memory))
            aco = next(row for row in main if row["algorithm"] == "aco")
            theta = next(row for row in main if row["algorithm"] == "theta_star")
            self.assertEqual((aco["n_valid"], aco["n_runs"], aco["success_rate"]), (4, 5, 0.8))
            self.assertEqual((aco["runtime_s_n"], aco["gap_pct_n"], aco["gap_pct_median"]), (6, 2, 30))
            self.assertEqual((aco["peak_memory_bytes_n"], aco["peak_memory_bytes_median"]), (1, 2048))
            self.assertEqual((theta["n_valid"], theta["gap_pct_median"]), (1, -20))
            theta_case = next(row for row in cases if row["algorithm"] == "theta_star" and row["case_id"] == 0)
            self.assertEqual((theta_case["baseline_length"], theta_case["gap_pct_median"]), (10, -20))
            same_cell = next(row for row in cases if row["algorithm"] == "aco" and row["case_id"] == 1)
            missing_baseline = next(row for row in cases if row["algorithm"] == "aco" and row["case_id"] == 2)
            self.assertIsNone(same_cell["gap_pct_median"])
            self.assertIsNone(missing_baseline["gap_pct_median"])
            paired = next(row for row in tests if (row["algorithm_a"], row["algorithm_b"]) == ("aco", "astar"))
            self.assertEqual((paired["n_pairs"], paired["n_nonzero"]), (2, 1))

    def test_wilcoxon_matches_map_and_case_after_aggregating_seeds(self):
        # Both maps reuse ID 0. Only map A, case 1 has valid observations on both sides.
        samples = [
            ("aco", "a.map", 0, 0, 100),
            ("aco", "a.map", 1, 0, 12),
            ("aco", "a.map", 1, 1, 16),
            ("astar", "b.map", 0, 0, 45),
            ("astar", "a.map", 1, 0, 10),
            ("astar", "a.map", 0, 0, None),
        ]
        rows = [
            dict(algorithm=algorithm, family="random", map_name=name, case_id=case_id,
                 seed=seed, success=length is not None, valid=length is not None, length=length)
            for algorithm, name, case_id, seed, length in samples
        ]
        with TemporaryDirectory() as temp:
            path = write_table(Path(temp) / "partial.csv", CSV_COLUMNS, rows)
            _, _, comparisons = build_tables(read_trials(path))
        paired, = comparisons
        self.assertEqual((paired["n_cases_a"], paired["n_cases_b"], paired["n_pairs"]), (2, 2, 1))
        self.assertEqual(paired["median_difference"], 4.0)

    def test_mixed_code_revisions_require_explicit_selection(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "mixed.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                for revision in ("old", "new"):
                    writer.writerow(dict(algorithm="astar", family="fixture", map_name="tiny.map",
                                         case_id=0, seed=0, success=False, code_id=revision, run_id=revision))
            with self.assertRaisesRegex(ValueError, "choose one revision"):
                read_trials(path)
            self.assertEqual([row.code_id for row in read_trials(path, code_id="new")], ["new"])
