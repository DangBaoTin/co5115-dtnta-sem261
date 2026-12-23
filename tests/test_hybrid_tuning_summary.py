"""Tests for the hybrid tuning summary."""

import unittest

from experiments.hybrid_tuning_summary import (
    BASE_LABEL,
    COMBINED_LABEL,
    PLAIN_LABEL,
    changed_settings,
    render_latex,
)


def row(label, changes=None, solved=100, gap=2.0, optimal=50, nodes=230_000.0):
    return {
        "label": label,
        "changes": changes or {},
        "runs": 100,
        "solved": solved,
        "gap_mean": gap,
        "optimal": optimal,
        "nodes_mean": nodes,
    }


class ChangedSettingsTest(unittest.TestCase):
    def test_values_equal_to_the_base_are_not_changes(self):
        params = {"repair_max_span": 30, "polish_rounds": 100, "alpha": 2.0}
        self.assertEqual(changed_settings(params), {})

    def test_reports_only_tuned_settings_that_differ(self):
        params = {"repair_max_span": 120, "polish_rounds": 100, "beta": 8.0}
        self.assertEqual(changed_settings(params), {"repair_max_span": 120})

    def test_baseline_and_tau_min_count_as_changes_when_given(self):
        params = {"seed_baseline": 0.1, "tau_min": 1e-4}
        self.assertEqual(changed_settings(params), params)


class RenderLatexTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            row(PLAIN_LABEL, solved=49, gap=1.75, nodes=0.0),
            row(BASE_LABEL),
            row("repair_max_span", {"repair_max_span": 10}, gap=3.6),
            row("repair_max_span", {"repair_max_span": 120}, gap=0.45),
            row("polish_rounds", {"polish_rounds": 300}, gap=2.0),
            row("tau_min", {"tau_min": 1e-4}),
            row(COMBINED_LABEL, {"repair_max_span": 120, "polish_rounds": 300}),
        ]
        self.text = render_latex(self.rows)

    def test_is_a_complete_longtable(self):
        self.assertTrue(self.text.startswith("\\begin{longtable}"))
        self.assertTrue(self.text.rstrip().endswith("\\end{longtable}"))

    def test_block_lists_base_among_the_values_in_order(self):
        lines = [line for line in self.text.splitlines() if "Repair span" in line]
        values = [line.split("=")[1].split("\\")[0].strip() for line in lines]
        self.assertEqual(values, ["10", "30", "120"])
        self.assertIn("(base)", lines[1])

    def test_stars_the_final_value_in_every_block(self):
        starred = [line for line in self.text.splitlines() if "\\star" in line]
        self.assertEqual(len(starred), 3)
        self.assertIn("Repair span $M$ \\(= 120\\)", starred[0])
        self.assertIn("Polishing calls $R$ \\(= 100\\) (base)", starred[1])
        self.assertIn("\\(= 0.01\\) (base)", starred[2])

    def test_pheromone_base_values_are_shown_as_numbers(self):
        self.assertNotIn("default", self.text)
        lines = [x for x in self.text.splitlines() if "Minimum pheromone" in x]
        self.assertEqual(len(lines), 2)
        self.assertIn("= 0.0001", lines[0])

    def test_shows_solved_runs_and_nodes_in_thousands(self):
        self.assertIn("49/100", self.text)
        self.assertIn("230 \\\\", self.text)

    def test_combined_rows_name_their_settings(self):
        line = next(x for x in self.text.splitlines() if "Combined" in x)
        self.assertIn("M = 120", line)
        self.assertIn("R = 300", line)


if __name__ == "__main__":
    unittest.main()
