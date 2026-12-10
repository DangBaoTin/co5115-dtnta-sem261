"""Verify cProfile artifacts on a solver with a known result."""

import csv
import json
import pstats
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.profile import profile_case
from src.core.result import Result, get_algorithm, register_algorithm


def fixture_answer(grid, start, goal, seed, budget):
    return Result(path=[start, (1, 0), goal], success=True, length=2.0)


class TestProfile(unittest.TestCase):
    def test_profile_writes_hotspots_and_reproducibility_metadata(self):
        config = Path(__file__).resolve().parents[1] / "experiments/configs/smoke.json"
        original = get_algorithm("astar")
        self.addCleanup(register_algorithm, "astar", original)
        register_algorithm("astar", fixture_answer)
        with TemporaryDirectory() as temp:
            raw, table, metadata = profile_case(config, temp, algorithm="astar")
            self.assertTrue(any(name == "fixture_answer" for _, _, name in pstats.Stats(str(raw)).stats))
            with table.open(newline="", encoding="utf-8") as stream:
                self.assertIn("fixture_answer", {row["function"] for row in csv.DictReader(stream)})
            result = json.loads(metadata.read_text(encoding="utf-8"))
            self.assertEqual((result["status"], result["seed"], result["validated_length"]), ("ok", 7, 2.0))
            self.assertTrue(result["matches_movingai"])
            self.assertIn("cpu_model", result["environment"])
            self.assertIn("cProfile", result["measurement_methods"])
