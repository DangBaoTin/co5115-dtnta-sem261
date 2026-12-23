"""Integration tests through the MovingAI loaders, solver registry and CSV writer."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import Mock, patch

from experiments.run import CSV_COLUMNS, run_experiments
from src.core.result import Budget, Result, get_algorithm, register_algorithm


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "experiments" / "configs" / "smoke.json"


def slow_first_case(grid, start, goal, seed, budget):
    if seed == 7:
        sleep(30)
    return Result(path=[start, (1, 0), goal], success=True, length=2.0)


def error_on_first_seed(grid, start, goal, seed, budget):
    if seed == 7:
        raise RuntimeError("bad seed, 7\nsolver failed")
    return Result(path=[start, (1, 0), goal], success=True, length=2.0)


class TestRun(unittest.TestCase):
    def setUp(self):
        temp_dir = TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.output = Path(temp_dir.name) / "results" / "smoke.csv"

        self.original_solver = get_algorithm("astar")
        self.addCleanup(register_algorithm, "astar", self.original_solver)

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
            history=[(0.001, 2.0)],
        )

        run_experiments(CONFIG, self.output, isolate=False)
        with self.output.open("a", encoding="utf-8") as stream:
            stream.write("torn,row")
        run_experiments(CONFIG, self.output, isolate=False)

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
        self.assertEqual(row["valid"], "True")
        self.assertEqual(row["baseline_matches"], "True")
        self.assertEqual(float(row["first_solution_time"]), 0.001)
        saved_history = (self.output.parent / row["history_file"]).read_text(encoding="utf-8")
        self.assertEqual(json.loads(saved_history), [[0.001, 2.0]])

    def test_unsuccessful_run(self):
        self.solver.return_value = Result(success=False, evaluations=100)

        run_experiments(CONFIG, self.output, isolate=False)

        row, = self.read_rows()
        self.assertEqual(row["success"], "False")
        self.assertEqual(row["evaluations"], "100")
        self.assertEqual(row["length"], "")
        self.assertEqual(row["gap"], "")
        self.assertEqual(row["valid"], "")

    def test_solver_exception_is_recorded_and_next_seed_runs(self):
        register_algorithm("astar", error_on_first_seed)
        config_path = self.copy_config(seeds=[7, 8], stochastic=True)
        run_experiments(config_path, self.output)
        run_experiments(config_path, self.output)

        failed, solved = self.read_rows()
        self.assertEqual((failed["seed"], failed["status"], failed["success"]), ("7", "error", "False"))
        self.assertEqual(failed["error"], "RuntimeError: bad seed, 7 solver failed")
        self.assertEqual((failed["length"], failed["gap"], failed["history_file"]), ("", "", ""))
        self.assertEqual((solved["seed"], solved["status"]), ("8", "ok"))

    def test_interrupted_batch_retries_only_unfinished_seeds(self):
        config_path = self.copy_config(seeds=[7, 8, 9], stochastic=True)
        answer = Result(path=[(0, 0), (1, 0), (2, 0)], success=True, length=2.0)
        self.solver.side_effect = [answer, KeyboardInterrupt(), answer, answer]
        with self.assertRaises(KeyboardInterrupt):
            run_experiments(config_path, self.output, isolate=False)
        first, = self.read_rows()
        self.assertEqual(first["seed"], "7")

        run_experiments(config_path, self.output, isolate=False)
        rows = self.read_rows()
        self.assertEqual([call.kwargs["seed"] for call in self.solver.call_args_list], [7, 8, 8, 9])
        self.assertEqual([row["seed"] for row in rows], ["7", "8", "9"])
        self.assertEqual(rows[0], first)
        self.assertTrue(all(row["status"] == "ok" for row in rows))

    def test_changed_budget_or_parameters_identify_new_runs(self):
        self.solver.return_value = Result()
        run_experiments(CONFIG, self.output, isolate=False)
        budget = Budget(max_evals=50, max_time=0.5)
        run_experiments(CONFIG, self.output, budget=budget, isolate=False)
        run_experiments(CONFIG, self.output, budget=budget, isolate=False, w=2.0)
        original, changed_budget, changed_params = self.read_rows()
        self.assertEqual(changed_budget["max_evals"], "50")
        self.assertEqual(len({original["run_id"], changed_budget["run_id"], changed_params["run_id"]}), 3)

    def test_resume_reacts_to_hybrid_config_edits(self):
        name = "hybrid_aco_astar"
        self.addCleanup(register_algorithm, name, get_algorithm(name))
        register_algorithm(name, self.solver)
        self.solver.return_value = Result(path=[(0, 0), (1, 0), (2, 0)], success=True, length=2.0)
        for repair in (True, False, True):
            config_path = self.copy_config(algorithm=name, params={"use_astar_repair": repair})
            run_experiments(config_path, self.output, isolate=False)

        enabled, disabled = self.read_rows()
        self.assertNotEqual(enabled["config_id"], disabled["config_id"])
        self.assertNotEqual(enabled["run_id"], disabled["run_id"])
        self.assertEqual([call.kwargs["use_astar_repair"] for call in self.solver.call_args_list], [True, False])

    def test_rejects_invalid_endpoints_blocked_cells_corner_cuts_and_lengths(self):
        self.solver.side_effect = [
            Result(path=[(1, 0), (2, 0)], success=True, length=1.0),
            Result(path=[(0, 0), (1, 0)], success=True, length=1.0),
            Result(path=[(0, 0), (1, 1), (2, 0)], success=True, length=2.0),
            Result(path=[(0, 0), (1, 0), (2, 1), (2, 0)], success=True, length=2 + 2 ** 0.5),
            Result(path=[(0, 0), (1, 0), (2, 0)], success=True, length=3.0),
        ]
        config_path = self.copy_config(seeds=[0, 1, 2, 3, 4], stochastic=True)
        run_experiments(config_path, self.output, isolate=False)
        reasons = ["endpoints", "endpoints", "blocked", "invalid grid edge", "length"]
        for row, reason in zip(self.read_rows(), reasons, strict=True):
            with self.subTest(seed=row["seed"]):
                self.assertIn(reason, row["error"])
                self.assertEqual((row["status"], row["valid"], row["success"]), ("invalid_path", "False", "False"))
                self.assertEqual((row["length"], row["gap"]), ("", ""))

    def test_invalid_grid_path_and_accepted_any_angle_path(self):
        self.solver.return_value = Result(path=[(0, 0), (2, 0)], success=True, length=2.0)
        run_experiments(CONFIG, self.output, isolate=False)
        row, = self.read_rows()
        self.assertEqual((row["status"], row["success"], row["valid"]), ("invalid_path", "False", "False"))

        config_path = self.copy_config(movement="any_angle")
        with patch("src.core.geometry.is_valid_path", return_value=True) as validator:
            with patch("src.core.geometry.path_length", return_value=2.0):
                run_experiments(config_path, self.output, isolate=False)
        validator.assert_called_once()
        self.assertEqual(self.read_rows()[1]["status"], "ok")

    def test_watchdog_recovers_for_the_next_seed(self):
        register_algorithm("astar", slow_first_case)
        config_path = self.copy_config(seeds=[7, 8], stochastic=True)
        run_experiments(config_path, self.output, budget=Budget(max_time=0.2))
        first, second = self.read_rows()
        self.assertEqual(first["status"], "timeout")
        self.assertLess(float(first["runtime"]), 5.0)
        self.assertEqual(second["status"], "ok")

    def test_first_across_the_cape_case_with_real_astar(self):
        map_path = REPO_ROOT / "data/maps/examples/AcrosstheCape.map"
        scenario_path = map_path.with_suffix(".map.scen")
        if not map_path.is_file() or not scenario_path.is_file():
            self.skipTest("Local Across the Cape pair is not installed")
        register_algorithm("astar", self.original_solver)
        config_path = self.copy_config(family="example", map=str(map_path), scen=str(scenario_path))
        run_experiments(config_path, self.output)
        row, = self.read_rows()
        self.assertEqual((row["map_name"], row["case_id"]), ("AcrosstheCape.map", "0"))
        self.assertEqual((row["status"], row["valid"]), ("ok", "True"))
        self.assertEqual(row["baseline_matches"], "True")
        self.assertEqual(float(row["length"]), 2.0)
        self.assertEqual(float(row["gap"]), 0.0)

    def test_memory_and_timing_share_trial_id_and_record_environment(self):
        self.solver.return_value = Result(
            path=[(0, 0), (1, 0), (2, 0)], success=True, length=2.0,
        )
        run_experiments(CONFIG, self.output, isolate=False)
        run_experiments(CONFIG, self.output, isolate=False, measure_memory=True)
        timing, memory = self.read_rows()
        self.assertEqual(timing["trial_id"], memory["trial_id"])
        self.assertNotEqual(timing["run_id"], memory["run_id"])
        self.assertEqual(timing["peak_memory_bytes"], "")
        self.assertGreaterEqual(int(memory["peak_memory_bytes"]), 0)
        sidecar = self.output.with_name(self.output.name + ".environment.json")
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertIn("python", recorded["environment"])
        self.assertIn(timing["code_id"], recorded["code_revisions"])
        self.assertEqual(set(recorded["measurement_methods"]), {"timing", "tracemalloc"})

    def copy_config(self, **updates):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        for key in ("map", "scen"):
            config[key] = str((CONFIG.parent / config[key]).resolve())
        path = self.output.parent.parent / "config.json"
        path.write_text(json.dumps({**config, **updates}), encoding="utf-8")
        return path
