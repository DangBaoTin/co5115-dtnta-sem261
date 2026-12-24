"""Exercise plots and exported values with clearly synthetic benchmark rows."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.plots import cost_time_rows, generate_all_plots
from experiments.run import CSV_COLUMNS
from experiments.stats import read_trials, write_table


def write_demo_inputs(directory):
    directory.mkdir(parents=True, exist_ok=True)
    run_path = directory / "synthetic-timing.csv"
    histories = directory / "synthetic-histories"
    histories.mkdir(exist_ok=True)
    rows = []
    map_specs = (
        ("random", "random512-10-1.map", 0), ("random", "random512-20-1.map", 1),
        ("random", "random512-30-1.map", 2), ("rooms", "8room_001.map", 2),
        ("rooms", "16room_001.map", 1), ("rooms", "32room_001.map", 0),
        ("rooms", "64room_001.map", 0),
    )
    for family, name, difficulty in map_specs:
        for case_id, baseline in enumerate((12, 24, 45, 64, 82, 110)):
            for algorithm, seeds in (("astar", [0]), ("theta_star", [0]),
                                     ("aco", [0, 1, 2, 3, 4]), ("hybrid_aco_astar", [0, 1, 2, 3, 4])):
                for seed in seeds:
                    timeout = algorithm == "aco" and (seed + case_id) % 6 < difficulty
                    ratio = {"astar": 1, "theta_star": 0.95, "aco": 1.10 + difficulty * 0.12,
                             "hybrid_aco_astar": 1.04 + difficulty * 0.025}[algorithm]
                    if algorithm in {"aco", "hybrid_aco_astar"}:
                        ratio += (seed - 2) * 0.016 + case_id * 0.003
                    length = None if timeout else round(baseline * ratio, 6)
                    runtime = 0.01 * (case_id + 1) if algorithm in {"astar", "theta_star"} else 0.5
                    index = len(rows)
                    row = dict(
                        algorithm=algorithm, family=family, map_name=name, case_id=case_id, seed=seed,
                        success=not timeout, valid=not timeout, length=length, optimal_length=baseline,
                        status="timeout" if timeout else "ok", runtime=runtime,
                        baseline_matches=algorithm == "astar", config_id=algorithm,
                        code_id="synthetic-fixture", run_id=f"synthetic-{index}", max_time=0.5,
                    )
                    if not timeout and algorithm in {"aco", "hybrid_aco_astar"}:
                        history = histories / f"{index}.json"
                        history.write_text(json.dumps([
                            [0.1 + 0.04 * seed, length * 1.16], [0.35 + 0.02 * seed, length],
                        ]), encoding="utf-8")
                        row["history_file"] = history.relative_to(directory).as_posix()
                    rows.append(row)
    write_table(run_path, CSV_COLUMNS, rows)
    scaling_path = directory / "synthetic-scaling.csv"
    scaling = []
    for side in (256, 512, 1024):
        for algorithm, rate in (("astar", 0.015), ("theta_star", 0.03)):
            for case_id in range(3):
                scaling.append(dict(
                    algorithm=algorithm, config_id=algorithm, family="street",
                    map_name=f"Berlin_0_{side}.map", width=side, height=side, case_id=case_id, seed=0,
                    success=True, valid=True, status="ok", code_id="synthetic-fixture",
                    run_id=f"{side}-{case_id}-{algorithm}", length=30.0,
                    runtime=rate * (side / 256) ** 2 * (1 + case_id / 10),
                ))
    write_table(scaling_path, CSV_COLUMNS, scaling)
    return run_path, scaling_path


class TestPlots(unittest.TestCase):
    def test_all_failed_csv_exports_figures_and_blank_quality_metrics(self):
        rows = [
            dict(algorithm=algorithm, family="random", map_name="random512-10-1.map",
                 case_id=0, seed=seed, success=False, valid=False, status=status,
                 runtime=runtime, length=length, optimal_length=10.0)
            for algorithm, seed, status, runtime, length in [
                ("astar", 0, "error", 0.01, None),
                ("aco", 0, "timeout", 1.0, "inf"),
                ("aco", 1, "failed", 0.5, "nan"),
            ]
        ]
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            results = write_table(directory / "failed.csv", CSV_COLUMNS, rows)
            outputs = generate_all_plots(results, directory)
            figures = [path for path in outputs if path.suffix == ".png"]
            self.assertEqual(len(figures), 5)
            self.assertTrue(all(path.stat().st_size > 0 for path in figures))

            with (directory / "main_summary.csv").open(newline="", encoding="utf-8") as stream:
                summary = {row["algorithm"]: row for row in csv.DictReader(stream)}
            self.assertEqual((summary["aco"]["n_runs"], summary["astar"]["n_runs"]), ("2", "1"))
            self.assertEqual(float(summary["aco"]["runtime_s_median"]), 0.75)
            for row in summary.values():
                self.assertEqual((row["n_valid"], float(row["success_rate"])), ("0", 0.0))
                self.assertEqual((row["length_median"], row["gap_pct_median"]), ("", ""))

            with (directory / "paired_wilcoxon.csv").open(newline="", encoding="utf-8") as stream:
                comparison, = csv.DictReader(stream)
            self.assertEqual(comparison["n_pairs"], "0")
            self.assertEqual((comparison["pvalue"], comparison["pvalue_holm"]), ("", ""))
            self.assertEqual(cost_time_rows(read_trials(results)), [])

    def test_generates_all_plots_and_recovers_quadratic_slope(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            results, scaling = write_demo_inputs(directory / "inputs")
            paths = generate_all_plots(results, directory, scaling_csv=scaling)

            pngs = {path.name for path in paths if path.suffix == ".png"}
            self.assertEqual(pngs, {"path_length_boxplot.png", "gap_by_map.png",
                                    "success_rate.png", "cost_time.png", "scaling.png"})
            for png in pngs:
                self.assertEqual((directory / png).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            with (directory / "scaling_fit.csv").open(newline="", encoding="utf-8") as stream:
                fits = list(csv.DictReader(stream))
            self.assertEqual(len(fits), 2)
            for fit in fits:
                self.assertEqual(int(fit["n_sizes"]), 3)
                self.assertAlmostEqual(float(fit["slope"]), 2.0)

            cost_rows = cost_time_rows(read_trials(results))
            aco = [row for row in cost_rows if row["family"] == "random" and row["algorithm"] == "aco"]
            self.assertEqual((aco[0]["time_s"], aco[0]["n_with_cost"]), (0, 0))
            self.assertIsNone(aco[0]["median_cost_pct"])
            self.assertLess(aco[-1]["n_with_cost"], aco[-1]["n_eligible"])
            self.assertGreater(aco[-1]["median_cost_pct"], 100)
