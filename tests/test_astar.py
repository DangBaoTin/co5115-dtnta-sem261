"""Unit tests for src/algorithms/astar.py (Owner: P1)."""

from __future__ import annotations

import csv
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.run import CSV_COLUMNS, run_experiments
from src.algorithms import astar
from src.core import Grid, euclidean, octile, zero
from src.core.movingai import load_map, load_scen
from src.core.result import Budget, Cell, Result, Solver, get_algorithm

REPO_ROOT = Path(__file__).resolve().parents[1]


def assert_valid_grid_path(
    testcase: unittest.TestCase,
    grid: Grid,
    start: Cell,
    goal: Cell,
    result: Result,
) -> float:
    """Verify path endpoints, free cells, legal 8-connected steps, and length."""
    testcase.assertTrue(result.success)
    testcase.assertEqual(result.stop_reason, "solved")
    testcase.assertTrue(result.path)
    testcase.assertEqual(result.path[0], start)
    testcase.assertEqual(result.path[-1], goal)

    for cell in result.path:
        testcase.assertTrue(grid.is_free(cell), f"Blocked or OOB cell in path: {cell}")

    costs: list[float] = []
    for u, v in zip(result.path, result.path[1:]):
        step_cost = dict(grid.neighbours(u)).get(v)
        testcase.assertIsNotNone(step_cost, f"Illegal step {u} -> {v}")
        assert step_cost is not None
        costs.append(step_cost)

    recomputed = math.fsum(costs)
    testcase.assertTrue(
        math.isclose(recomputed, result.length, abs_tol=1e-9, rel_tol=1e-9),
        f"Reported length {result.length} != recomputed {recomputed}",
    )
    return recomputed


class TestAStarContractAndEdgeCases(unittest.TestCase):
    def test_registered_solver_matches_protocol(self) -> None:
        solver = get_algorithm("astar")
        self.assertIs(solver, astar.solve)
        self.assertIsInstance(solver, Solver)

    def test_same_cell_free_returns_zero_length(self) -> None:
        grid = Grid.from_strings(["...", "...", "..."])
        res = astar.solve(grid, (1, 1), (1, 1))
        assert_valid_grid_path(self, grid, (1, 1), (1, 1), res)
        self.assertEqual(res.path, [(1, 1)])
        self.assertEqual(res.length, 0.0)
        self.assertEqual(res.nodes_expanded, 0)
        self.assertEqual(res.evaluations, 0)
        self.assertEqual(len(res.history), 1)
        self.assertEqual(res.history[0][1], 0.0)
        self.assertGreaterEqual(res.history[0][0], 0.0)
        self.assertLessEqual(res.history[0][0], res.runtime)

    def test_blocked_or_out_of_bounds_endpoints(self) -> None:
        grid = Grid.from_strings([".#", ".."])
        bad_pairs = [
            ((1, 0), (0, 0)),   # blocked start
            ((0, 0), (1, 0)),   # blocked goal
            ((1, 0), (1, 0)),   # blocked same cell
            ((-1, 0), (0, 0)),  # out-of-bounds start
            ((0, 0), (2, 0)),   # out-of-bounds goal
        ]
        for start, goal in bad_pairs:
            with self.subTest(start=start, goal=goal):
                res = astar.solve(grid, start, goal)
                self.assertFalse(res.success)
                self.assertEqual(res.path, [])
                self.assertTrue(math.isinf(res.length))
                self.assertEqual(res.nodes_expanded, 0)
                self.assertEqual(res.evaluations, 0)
                self.assertEqual(res.history, [])
                self.assertEqual(res.stop_reason, "no_solution")

    def test_unreachable_goal_returns_no_solution(self) -> None:
        grid = Grid.from_strings([
            "..#..",
            "..#..",
            "#####",
            ".....",
        ])
        res = astar.solve(grid, (0, 0), (4, 3))
        self.assertFalse(res.success)
        self.assertEqual(res.path, [])
        self.assertTrue(math.isinf(res.length))
        self.assertGreater(res.nodes_expanded, 0)
        self.assertEqual(res.evaluations, 0)
        self.assertEqual(res.stop_reason, "no_solution")

    def test_invalid_weight_and_heuristic_inputs_raise(self) -> None:
        grid = Grid.from_strings([".."])
        for bad_w in (-0.1, -1, math.nan, math.inf, -math.inf, True, "1.0"):
            with self.subTest(w=bad_w), self.assertRaises(ValueError):
                astar.solve(grid, (0, 0), (1, 0), w=bad_w)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            astar.solve(grid, (0, 0), (1, 0), heuristic="manhattan")

        with self.assertRaises(TypeError):
            astar.solve(grid, (0, 0), (1, 0), heuristic=123)  # type: ignore[arg-type]

    def test_deterministic_across_seeds(self) -> None:
        grid = Grid.from_strings([
            ".....",
            ".###.",
            ".....",
            ".###.",
            ".....",
        ])
        r1 = astar.solve(grid, (0, 0), (4, 4), seed=0)
        r2 = astar.solve(grid, (0, 0), (4, 4), seed=42)
        self.assertEqual(r1.path, r2.path)
        self.assertEqual(r1.length, r2.length)
        self.assertEqual(r1.nodes_expanded, r2.nodes_expanded)


class TestAStarOptimalityAndRules(unittest.TestCase):
    def test_open_grid_matches_octile_distance(self) -> None:
        grid = Grid.from_strings(["." * 8 for _ in range(6)])
        for start, goal in [
            ((0, 0), (5, 0)),
            ((0, 0), (4, 4)),
            ((1, 1), (6, 4)),
            ((6, 5), (0, 1)),
        ]:
            with self.subTest(start=start, goal=goal):
                res = astar.solve(grid, start, goal)
                assert_valid_grid_path(self, grid, start, goal, res)
                self.assertAlmostEqual(res.length, octile(start, goal), places=9)

    def test_no_corner_cutting_around_single_wall(self) -> None:
        grid = Grid.from_strings([
            ".#.",
            "...",
            "...",
        ])
        res = astar.solve(grid, (0, 0), (1, 1))
        assert_valid_grid_path(self, grid, (0, 0), (1, 1), res)
        self.assertEqual(res.path, [(0, 0), (0, 1), (1, 1)])
        self.assertAlmostEqual(res.length, 2.0, places=9)

    def test_double_wall_diagonal_pinch_is_unreachable(self) -> None:
        grid = Grid.from_strings([
            ".#",
            "#.",
        ])
        res = astar.solve(grid, (0, 0), (1, 1))
        self.assertFalse(res.success)
        self.assertEqual(res.stop_reason, "no_solution")

    def test_u_shaped_trap_matches_dijkstra_optimal_length(self) -> None:
        grid = Grid.from_strings([
            ".......",
            ".#####.",
            ".....#.",
            ".###.#.",
            ".......",
        ])
        res_octile = astar.solve(grid, (2, 2), (6, 2), heuristic=octile)
        res_dijkstra = astar.solve(grid, (2, 2), (6, 2), heuristic=zero)
        assert_valid_grid_path(self, grid, (2, 2), (6, 2), res_octile)
        assert_valid_grid_path(self, grid, (2, 2), (6, 2), res_dijkstra)
        self.assertAlmostEqual(res_octile.length, res_dijkstra.length, places=9)


class TestAStarHeuristicsAndWeighting(unittest.TestCase):
    def test_heuristic_callables_and_names_agree_and_ablate(self) -> None:
        rows = [["." for _ in range(20)] for _ in range(20)]
        for y in range(4, 16):
            rows[y][10] = "#"
        grid = Grid.from_strings(["".join(row) for row in rows])
        start, goal = (2, 10), (17, 10)

        res_oct_fn = astar.solve(grid, start, goal, heuristic=octile)
        res_euc_fn = astar.solve(grid, start, goal, heuristic=euclidean)
        res_zero_fn = astar.solve(grid, start, goal, heuristic=zero)

        res_oct_str = astar.solve(grid, start, goal, heuristic="octile")
        res_euc_str = astar.solve(grid, start, goal, heuristic="euclidean")
        res_zero_str = astar.solve(grid, start, goal, heuristic="zero")

        for r in (res_oct_fn, res_euc_fn, res_zero_fn, res_oct_str, res_euc_str, res_zero_str):
            assert_valid_grid_path(self, grid, start, goal, r)
            self.assertAlmostEqual(r.length, res_zero_fn.length, places=9)

        self.assertEqual(res_oct_fn.nodes_expanded, res_oct_str.nodes_expanded)
        self.assertEqual(res_euc_fn.nodes_expanded, res_euc_str.nodes_expanded)
        self.assertEqual(res_zero_fn.nodes_expanded, res_zero_str.nodes_expanded)

        self.assertLessEqual(res_oct_fn.nodes_expanded, res_euc_fn.nodes_expanded)
        self.assertLessEqual(res_euc_fn.nodes_expanded, res_zero_fn.nodes_expanded)
        self.assertLess(res_oct_fn.nodes_expanded, res_zero_fn.nodes_expanded)

    def test_weighted_astar_bounds_and_zero_weight_equals_dijkstra(self) -> None:
        grid = Grid.from_strings([
            "............",
            ".##########.",
            ".#........#.",
            ".#........#.",
            "..........#.",
            "............",
        ])
        start, goal = (5, 2), (5, 0)

        optimal = astar.solve(grid, start, goal, w=1.0)
        dijkstra = astar.solve(grid, start, goal, w=0.0)
        by_zero_h = astar.solve(grid, start, goal, heuristic=zero)
        assert_valid_grid_path(self, grid, start, goal, optimal)
        assert_valid_grid_path(self, grid, start, goal, dijkstra)
        self.assertAlmostEqual(dijkstra.length, optimal.length, places=9)
        self.assertEqual(dijkstra.nodes_expanded, by_zero_h.nodes_expanded)

        for w in (1.5, 2.0, 5.0):
            with self.subTest(w=w):
                weighted = astar.solve(grid, start, goal, w=w)
                assert_valid_grid_path(self, grid, start, goal, weighted)
                self.assertGreaterEqual(weighted.length + 1e-9, optimal.length)
                self.assertLessEqual(weighted.length, w * optimal.length + 1e-9)


class TestAStarTraceHistoryAndBudget(unittest.TestCase):
    def test_record_trace_and_history(self) -> None:
        grid = Grid.from_strings([
            ".....",
            ".###.",
            ".....",
        ])
        start, goal = (0, 0), (4, 2)

        no_trace = astar.solve(grid, start, goal)
        self.assertIsNone(no_trace.trace)

        with_trace = astar.solve(grid, start, goal, record_trace=True)
        assert_valid_grid_path(self, grid, start, goal, with_trace)
        self.assertIsInstance(with_trace.trace, list)
        assert with_trace.trace is not None
        self.assertEqual(len(with_trace.trace), with_trace.nodes_expanded)
        self.assertEqual(with_trace.trace[0], start)
        self.assertEqual(len(set(with_trace.trace)), len(with_trace.trace))
        self.assertTrue(all(grid.is_free(cell) for cell in with_trace.trace))

        self.assertEqual(len(with_trace.history), 1)
        hist_time, hist_cost = with_trace.history[0]
        self.assertGreaterEqual(hist_time, 0.0)
        self.assertLessEqual(hist_time, with_trace.runtime)
        self.assertAlmostEqual(hist_cost, with_trace.length, places=9)

    def test_max_evals_does_not_truncate_astar(self) -> None:
        grid = Grid.from_strings(["." * 12 for _ in range(12)])
        res = astar.solve(
            grid,
            (0, 0),
            (11, 11),
            budget=Budget(max_evals=1, max_time=5.0),
        )
        assert_valid_grid_path(self, grid, (0, 0), (11, 11), res)
        self.assertGreater(res.nodes_expanded, 1)
        self.assertEqual(res.evaluations, 0)

    def test_max_time_budget_stops_search(self) -> None:
        grid = Grid.from_strings(["." * 25 for _ in range(25)])
        clock = iter([0.0, 2.0, 2.5])
        with patch("src.algorithms.astar.perf_counter", side_effect=lambda: next(clock, 3.0)):
            res = astar.solve(
                grid,
                (0, 0),
                (24, 24),
                budget=Budget(max_evals=10_000, max_time=1.0),
            )
        self.assertFalse(res.success)
        self.assertEqual(res.path, [])
        self.assertTrue(math.isinf(res.length))
        self.assertEqual(res.stop_reason, "max_time")


class TestAStarMovingAIIntegration(unittest.TestCase):
    def test_tiny_fixture_matches_scenario_optimal(self) -> None:
        map_path = REPO_ROOT / "tests" / "fixtures" / "tiny.map"
        scen_path = REPO_ROOT / "tests" / "fixtures" / "tiny.map.scen"
        grid = load_map(map_path)
        cases = load_scen(scen_path)
        for case in cases:
            res = astar.solve(grid, case.start, case.goal)
            assert_valid_grid_path(self, grid, case.start, case.goal, res)
            self.assertTrue(
                math.isclose(res.length, case.optimal_length, abs_tol=1e-6, rel_tol=1e-9),
            )

    def test_experiment_runner_smoke_with_real_astar(self) -> None:
        config_path = REPO_ROOT / "experiments" / "configs" / "smoke.json"
        with TemporaryDirectory() as temp_dir:
            output_csv = Path(temp_dir) / "smoke.csv"
            run_experiments(config_path, output_csv, isolate=False)
            with output_csv.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, list(CSV_COLUMNS))
                rows = list(reader)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["algorithm"], "astar")
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["valid"], "True")
        self.assertEqual(row["baseline_matches"], "True")
        self.assertEqual(float(row["gap"]), 0.0)

    def test_across_the_cape_sample_scenarios_match_optimal(self) -> None:
        map_path = REPO_ROOT / "data" / "maps" / "examples" / "AcrosstheCape.map"
        scen_path = map_path.with_suffix(".map.scen")
        if not map_path.is_file() or not scen_path.is_file():
            self.skipTest("Local Across the Cape pair is not installed")

        grid = load_map(map_path)
        scenarios = load_scen(scen_path)
        sample_indices = [0, len(scenarios) // 4, len(scenarios) // 2, (3 * len(scenarios)) // 4]
        for idx in sample_indices:
            case = scenarios[idx]
            with self.subTest(case_id=case.case_id):
                res = astar.solve(grid, case.start, case.goal)
                assert_valid_grid_path(self, grid, case.start, case.goal, res)
                self.assertTrue(
                    math.isclose(res.length, case.optimal_length, abs_tol=1e-6, rel_tol=1e-9),
                    f"Case {case.case_id}: expected {case.optimal_length}, got {res.length}",
                )


if __name__ == "__main__":
    unittest.main()
