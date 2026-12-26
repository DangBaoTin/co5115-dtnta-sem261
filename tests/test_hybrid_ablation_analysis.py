"""Tests for the hybrid ablation analysis, on a small synthetic run."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.hybrid_ablation_analysis import (
    PLAIN,
    Ablation,
    all_off_mismatches,
    contrast_rows,
    preparation_effect,
    render_summary,
    render_tests,
    sample_time_curves,
    summarize,
    variant_label,
)
from experiments.run import CSV_COLUMNS
from experiments.stats import write_table

HYBRID = "hybrid_aco_astar"
ON = {"use_wall_aware_hint": True, "use_pheromone_seeding": True,
      "use_astar_repair": True}
SEEDS = range(4)
OPTIMAL = {"short": 10.0, "long": 100.0}
CASE_ID = {"short": 0, "long": 1}


class VariantLabelTest(unittest.TestCase):
    def test_names_follow_the_components_that_are_on(self):
        self.assertEqual(variant_label("aco", {}), PLAIN)
        self.assertEqual(variant_label(HYBRID, ON), "H+S+R")
        self.assertEqual(variant_label(HYBRID, {"use_astar_repair": True}), "R")
        self.assertEqual(
            variant_label(
                HYBRID, {"use_pheromone_seeding": True, "seed_baseline": 1.0}
            ),
            "S flat",
        )

    def test_all_components_off_is_named_all_off(self):
        self.assertEqual(variant_label(HYBRID, {"use_astar_repair": False}), "all off")


class AnalysisTest(unittest.TestCase):
    """Variants: plain ACO fails on long cases, S ends 10% above the optimum on them,
    S+R reaches it, and the all-off hybrid copies plain ACO."""

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.csv = Path(self.temp.name) / "run.csv"
        folder = Path(self.temp.name) / "run.csv.configs"
        histories = Path(self.temp.name) / "run.csv.history"
        folder.mkdir()
        histories.mkdir()
        configs = {
            "aco": ("aco", {}),
            "off": (HYBRID, {"use_astar_repair": False}),
            "s": (HYBRID, {"use_pheromone_seeding": True}),
            "sr": (HYBRID, {"use_pheromone_seeding": True, "use_astar_repair": True}),
        }
        for name, (algorithm, params) in configs.items():
            (folder / f"{name}.json").write_text(
                json.dumps({"algorithm": algorithm, "params": params}), encoding="utf-8"
            )
        rows = []

        def add(
            config, algorithm, group, seed, length, points=(), evals=10_000, **extra
        ):
            index = len(rows)
            history = ""
            if points:
                history = f"run.csv.history/h{index}.json"
                target = Path(self.temp.name) / history
                target.write_text(json.dumps(points), encoding="utf-8")
            rows.append(dict(
                algorithm=algorithm, family="random", map_name="m.map",
                case_id=CASE_ID[group], case_group=group, seed=seed,
                success=length is not None, valid=length is not None, length=length,
                optimal_length=OPTIMAL[group], runtime=1.0,
                status="ok" if length else "failed",
                config_id=config, code_id="fixture", run_id=f"run{index}",
                trial_id=f"trial{index}", evaluations=evals, history_file=history,
                max_time=5.0, **extra,
            ))

        for group in OPTIMAL:
            add("astar", "astar", group, 0, OPTIMAL[group], baseline_matches=True)
        for seed in SEEDS:
            add("aco", "aco", "short", seed, 10.0, [[0.5, 10.0]])
            add("aco", "aco", "long", seed, None)
            add("off", HYBRID, "short", seed, 10.0, [[0.5, 10.0]])
            add("off", HYBRID, "long", seed, None)
            add("s", HYBRID, "short", seed, 10.0, [[0.1, 10.5], [1.0, 10.0]])
            improved = [[0.1, 110.0], [1.0, 109.0]] if seed == 0 else [[0.1, 110.0]]
            add("s", HYBRID, "long", seed, improved[-1][1], improved)
            add("sr", HYBRID, "short", seed, 10.0, [[0.5, 10.0]])
            add("sr", HYBRID, "long", seed, 100.0, [[0.5, 100.0]])
        write_table(self.csv, CSV_COLUMNS, rows)
        self.ablation = Ablation(self.csv)

    def test_summary_counts_solved_runs_and_mean_gap(self):
        rows = {(r["variant"], r["group"]): r for r in summarize(self.ablation)}
        self.assertEqual(rows[(PLAIN, "long")]["solved"], 0)
        self.assertIsNone(rows[(PLAIN, "long")]["gap_mean"])
        self.assertEqual(rows[("S", "long")]["solved"], 4)
        self.assertAlmostEqual(rows[("S", "long")]["gap_mean"], 9.75)
        self.assertEqual(rows[("S+R", "long")]["optimal"], 4)

    def test_summary_reports_a_95_percent_margin_for_the_mean_gap(self):
        rows = {(r["variant"], r["group"]): r for r in summarize(self.ablation)}
        self.assertIsNone(rows[(PLAIN, "long")]["gap_margin"])
        self.assertGreaterEqual(rows[("S", "long")]["gap_margin"], 0.0)
        self.assertIn("\\pm", render_summary(summarize(self.ablation)))

    def test_preparation_effect_compares_start_and_final_path(self):
        rows = preparation_effect(self.ablation, "long")
        row = next(r for r in rows if r["variant"] == "S")
        self.assertAlmostEqual(row["start_gap"], 10.0)
        self.assertAlmostEqual(row["final_gap"], 9.75)
        self.assertEqual(row["improved"], 1)

    def test_contrast_uses_matched_runs_where_both_found_a_path(self):
        rows = {(r["a"], r["b"], r["group"]): r for r in contrast_rows(self.ablation)}
        test = rows[("S+R", "S", "long")]
        self.assertEqual((test["n_pairs"], test["n_nonzero"]), (4, 4))
        self.assertLess(test["median_difference"], 0)
        self.assertLessEqual(test["pvalue_holm"], 1.0)
        self.assertNotIn(("S", PLAIN, "long"), rows)

    def test_all_off_matches_plain_aco_here(self):
        self.assertEqual(all_off_mismatches(self.ablation), 0)

    def test_median_curve_is_infinite_until_most_runs_have_a_path(self):
        clock, curve = sample_time_curves(self.ablation, "long")["S"]
        self.assertTrue(math.isinf(curve[0]))
        self.assertAlmostEqual(curve[clock.tolist().index(0.1)], 10.0, places=6)

    def test_tables_render_every_variant(self):
        summary = render_summary(summarize(self.ablation))
        self.assertIn("H+S+R", summary)
        self.assertIn("\\label{tab:ablation-summary}", summary)
        self.assertIn("S+R vs S", render_tests(contrast_rows(self.ablation)))


if __name__ == "__main__":
    unittest.main()
