"""Integration tests through the MovingAI loaders, solver registry and CSV writer."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from experiments.run import CSV_COLUMNS, run_experiments
from src.core.result import Budget, Result, get_algorithm, register_algorithm


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "experiments" / "configs" / "smoke.json"


class TestRun(unittest.TestCase):
    def setUp(self):
        temp_dir = TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.output = Path(temp_dir.name) / "results" / "smoke.csv"

        original_solver = get_algorithm("astar")
        self.addCleanup(register_algorithm, "astar", original_solver)

        self.solver = Mock()
        register_algorithm("astar", self.solver)

    def read_rows(self):
        with self.output.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, list(CSV_COLUMNS))
            return list(reader)

    def test_success_and_resume(self):
        self.solver.return_value = Result(
            path=[(0, 0), (1, 0), (2, 0)],
            success=True,
            length=2.0,
            nodes_expanded=3,
        )

        run_experiments(CONFIG, self.output)
        run_experiments(CONFIG, self.output)

        # The second call reads the completed row and skips the solver.
        self.solver.assert_called_once()

        grid, start, goal = self.solver.call_args.args
        self.assertFalse(grid.is_free((1, 1)))
        self.assertEqual((start, goal), ((0, 0), (2, 0)))
        self.assertEqual(
            self.solver.call_args.kwargs,
            {"seed": 7, "budget": Budget(max_evals=100, max_time=1.0)},
        )

        row, = self.read_rows()
        self.assertEqual(row["case_id"], "0")
        self.assertEqual(row["seed"], "7")
        self.assertEqual(row["success"], "True")
        self.assertEqual(float(row["length"]), 2.0)
        self.assertEqual(float(row["gap"]), 0.0)
        self.assertEqual(row["valid"], "")

    def test_unsuccessful_run(self):
        self.solver.return_value = Result(success=False, evaluations=100)

        run_experiments(CONFIG, self.output)

        row, = self.read_rows()
        self.assertEqual(row["success"], "False")
        self.assertEqual(row["evaluations"], "100")
        self.assertEqual(row["length"], "")
        self.assertEqual(row["gap"], "")
        self.assertEqual(row["valid"], "")

    def test_changed_budget_requires_separate_output(self):
        self.solver.return_value = Result()
        run_experiments(CONFIG, self.output)

        with self.assertRaisesRegex(ValueError, "another configuration"):
            run_experiments(
                CONFIG,
                self.output,
                budget=Budget(max_evals=50, max_time=0.5),
            )