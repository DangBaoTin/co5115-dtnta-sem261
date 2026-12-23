"""Tests for the hybrid cost profile."""

import random
import unittest

from experiments.hybrid_profile import (
    gap_percent,
    number,
    profile_case,
    render_cost_table,
    render_setup_table,
)
from src.core import Grid


def open_grid(width: int = 20, height: int = 20) -> Grid:
    return Grid.from_strings(["." * width] * height)


class HelperTest(unittest.TestCase):
    def test_gap_is_a_percentage_and_never_negative(self):
        self.assertAlmostEqual(gap_percent(110.0, 100.0), 10.0)
        self.assertEqual(gap_percent(100.0 - 1e-9, 100.0), 0.0)

    def test_number_uses_one_decimal_below_ten(self):
        self.assertEqual(number(3.14159), "3.1")
        self.assertEqual(number(12.6), "13")


class ProfileCaseTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(1)
        rows = [
            "".join("@" if rng.random() < 0.1 else "." for _ in range(30))
            for _ in range(30)
        ]
        rows[0] = "." + rows[0][1:]
        rows[-1] = rows[-1][:-1] + "."
        self.grid = Grid.from_strings(rows)

    def test_all_measurements_are_present_and_sensible(self):
        result = profile_case(
            self.grid, (0, 0), (29, 29), optimal=41.0, repeats=1, walks=20
        )
        for key in (
            "astar_nodes",
            "map_nodes",
            "seed_nodes",
            "polish_nodes",
            "repair_call_time",
            "walk_time",
        ):
            self.assertGreaterEqual(result[key], 0, key)
        self.assertGreater(result["map_nodes"], result["astar_nodes"] // 2)
        self.assertGreaterEqual(result["seed_gap"], 0.0)
        self.assertLessEqual(result["polish_gap"], result["seed_gap"] + 1e-9)


class RenderTest(unittest.TestCase):
    def setUp(self):
        profile = profile_case(open_grid(), (0, 0), (19, 19), 26.9, repeats=1, walks=5)
        self.rows = [
            {"map": "a", "group": "short", "free_cells": 1234, **profile},
            {"map": "b", "group": "long", "free_cells": 5678, **profile},
        ]

    def test_setup_table_has_a_row_per_case_and_a_rule_between_maps(self):
        text = render_setup_table(self.rows)
        self.assertEqual(text.count("& short &") + text.count("& long &"), 2)
        self.assertIn("1{,}234", text)
        self.assertIn("\\midrule\n    b &", text)

    def test_cost_table_is_a_complete_longtable(self):
        text = render_cost_table(self.rows)
        self.assertTrue(text.startswith("\\begin{longtable}"))
        self.assertIn("\\label{tab:hybrid-cost-measured}", text)
        self.assertTrue(text.rstrip().endswith("\\end{longtable}"))


if __name__ == "__main__":
    unittest.main()
