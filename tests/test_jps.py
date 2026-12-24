"""Unit tests for src/algorithms/jps.py (Owner: P1)."""

from __future__ import annotations

import csv
import json
import math
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.run import CSV_COLUMNS, run_experiments
from src.algorithms import astar, jps
from src.core import Grid, octile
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


class TestJPSContractAndEdgeCases(unittest.TestCase):
    def test_registered_solver_matches_protocol(self) -> None:
        solver = get_algorithm("jps")
        self.assertIs(solver, jps.solve)
        self.assertIsInstance(solver, Solver)

    def test_same_cell_free_returns_zero_length(self) -> None:
        grid = Grid.from_strings(["...", "...", "..."])
        res = jps.solve(grid, (1, 1), (1, 1))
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
                res = jps.solve(grid, start, goal)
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
        res = jps.solve(grid, (0, 0), (4, 3))
        self.assertFalse(res.success)
        self.assertEqual(res.path, [])
        self.assertTrue(math.isinf(res.length))
        self.assertGreater(res.nodes_expanded, 0)
        self.assertEqual(res.evaluations, 0)
        self.assertEqual(res.stop_reason, "no_solution")

    def test_deterministic_across_seeds(self) -> None:
        grid = Grid.from_strings([
            ".....",
            ".###.",
            ".....",
            ".###.",
            ".....",
        ])
        r1 = jps.solve(grid, (0, 0), (4, 4), seed=0)
        r2 = jps.solve(grid, (0, 0), (4, 4), seed=42)
        self.assertEqual(r1.path, r2.path)
        self.assertEqual(r1.length, r2.length)
        self.assertEqual(r1.nodes_expanded, r2.nodes_expanded)


class TestJPSOptimalityAndNoCornerCutting(unittest.TestCase):
    def test_open_grid_matches_octile_and_expands_fewer_nodes_than_astar(self) -> None:
        grid = Grid.from_strings(["." * 20 for _ in range(20)])
        for start, goal in [
            ((0, 0), (19, 0)),
            ((0, 0), (15, 15)),
            ((1, 2), (18, 13)),
            ((18, 17), (1, 2)),
        ]:
            with self.subTest(start=start, goal=goal):
                res_jps = jps.solve(grid, start, goal)
                res_astar = astar.solve(grid, start, goal)
                assert_valid_grid_path(self, grid, start, goal, res_jps)
                self.assertAlmostEqual(res_jps.length, octile(start, goal), places=9)
                self.assertAlmostEqual(res_jps.length, res_astar.length, places=9)
                self.assertLess(res_jps.nodes_expanded, res_astar.nodes_expanded)

    def test_single_wall_90_and_45_degree_turns_no_corner_cutting(self) -> None:
        grid = Grid.from_strings([
            "#..",
            "...",
            "...",
        ])
        res_90 = jps.solve(grid, (0, 1), (1, 0))
        assert_valid_grid_path(self, grid, (0, 1), (1, 0), res_90)
        self.assertEqual(res_90.path, [(0, 1), (1, 1), (1, 0)])
        self.assertAlmostEqual(res_90.length, 2.0, places=9)

        res_45 = jps.solve(grid, (0, 1), (2, 0))
        assert_valid_grid_path(self, grid, (0, 1), (2, 0), res_45)
        self.assertAlmostEqual(res_45.length, 1.0 + math.sqrt(2.0), places=9)

    def test_dead_end_corner_when_ahead_is_blocked(self) -> None:
        grid = Grid.from_strings([
            "#..",
            "..#",
            "###",
        ])
        res = jps.solve(grid, (0, 1), (1, 0))
        assert_valid_grid_path(self, grid, (0, 1), (1, 0), res)
        self.assertEqual(res.path, [(0, 1), (1, 1), (1, 0)])
        self.assertAlmostEqual(res.length, 2.0, places=9)

    def test_double_wall_diagonal_pinch_is_unreachable(self) -> None:
        grid = Grid.from_strings([
            ".#",
            "#.",
        ])
        res = jps.solve(grid, (0, 0), (1, 1))
        self.assertFalse(res.success)
        self.assertEqual(res.stop_reason, "no_solution")

    def test_diagonal_to_straight_to_90_degree_corner(self) -> None:
        grid = Grid.from_strings([
            ".#..",
            "....",
            "....",
        ])
        res_jps = jps.solve(grid, (0, 2), (2, 0))
        res_astar = astar.solve(grid, (0, 2), (2, 0))
        assert_valid_grid_path(self, grid, (0, 2), (2, 0), res_jps)
        self.assertAlmostEqual(res_jps.length, math.sqrt(2.0) + 2.0, places=9)
        self.assertAlmostEqual(res_jps.length, res_astar.length, places=9)

    def test_u_shaped_trap_and_multi_room_match_astar(self) -> None:
        trap = Grid.from_strings([
            ".......",
            ".#####.",
            ".....#.",
            ".###.#.",
            ".......",
        ])
        res_jps = jps.solve(trap, (2, 2), (6, 2))
        res_astar = astar.solve(trap, (2, 2), (6, 2))
        assert_valid_grid_path(self, trap, (2, 2), (6, 2), res_jps)
        self.assertAlmostEqual(res_jps.length, res_astar.length, places=9)

        rooms = Grid.from_strings([
            "...............#...............",
            "...............#...............",
            "...............#...............",
            "...............................",
            "...............#...............",
            "#####.#########################",
            "...............#...............",
            "...............#...............",
            "...............#...............",
            "...............#...............",
            "...............................",
            "...............#...............",
        ])
        room_jps = jps.solve(rooms, (1, 1), (29, 10))
        room_astar = astar.solve(rooms, (1, 1), (29, 10))
        assert_valid_grid_path(self, rooms, (1, 1), (29, 10), room_jps)
        self.assertAlmostEqual(room_jps.length, room_astar.length, places=9)
        self.assertLess(room_jps.nodes_expanded, room_astar.nodes_expanded)

    def test_randomized_differential_against_astar(self) -> None:
        rng = random.Random(20261219)
        for trial in range(60):
            width = rng.randint(5, 25)
            height = rng.randint(5, 25)
            density = (0.1, 0.25, 0.4)[trial % 3]
            walkable = [
                [rng.random() >= density for _ in range(width)]
                for _ in range(height)
            ]
            start = (rng.randrange(width), rng.randrange(height))
            goal = (rng.randrange(width), rng.randrange(height))
            walkable[start[1]][start[0]] = True
            walkable[goal[1]][goal[0]] = True
            grid = Grid(width=width, height=height, walkable=walkable)

            with self.subTest(trial=trial, width=width, height=height, density=density):
                res_jps = jps.solve(grid, start, goal)
                res_astar = astar.solve(grid, start, goal)
                self.assertEqual(res_jps.success, res_astar.success)
                self.assertEqual(res_jps.stop_reason, res_astar.stop_reason)
                if res_astar.success:
                    assert_valid_grid_path(self, grid, start, goal, res_jps)
                    self.assertTrue(
                        math.isclose(
                            res_jps.length,
                            res_astar.length,
                            abs_tol=1e-9,
                            rel_tol=1e-9,
                        ),
                        f"JPS {res_jps.length} != A* {res_astar.length}",
                    )
                else:
                    self.assertEqual(res_jps.path, [])
                    self.assertTrue(math.isinf(res_jps.length))

    def test_long_corridor_does_not_hit_recursion_limit(self) -> None:
        width = 1200
        grid = Grid.from_strings(["." * width, "." * width, "." * width])
        res = jps.solve(grid, (0, 1), (width - 1, 1))
        assert_valid_grid_path(self, grid, (0, 1), (width - 1, 1), res)
        self.assertAlmostEqual(res.length, float(width - 1), places=9)
        self.assertEqual(res.nodes_expanded, 1)


class TestJPSTraceHistoryAndBudget(unittest.TestCase):
    def test_record_trace_and_history(self) -> None:
        grid = Grid.from_strings([
            ".......",
            ".#####.",
            ".......",
        ])
        start, goal = (0, 0), (6, 2)

        no_trace = jps.solve(grid, start, goal)
        self.assertIsNone(no_trace.trace)

        with_trace = jps.solve(grid, start, goal, record_trace=True)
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

    def test_max_evals_does_not_truncate_jps(self) -> None:
        grid = Grid.from_strings([
            ".......",
            ".#####.",
            ".......",
            ".#####.",
            ".......",
        ])
        res = jps.solve(
            grid,
            (0, 0),
            (6, 4),
            budget=Budget(max_evals=1, max_time=5.0),
        )
        assert_valid_grid_path(self, grid, (0, 0), (6, 4), res)
        self.assertGreater(res.nodes_expanded, 1)
        self.assertEqual(res.evaluations, 0)

    def test_max_time_budget_stops_search(self) -> None:
        grid = Grid.from_strings(["." * 25 for _ in range(25)])
        clock = iter([0.0, 2.0, 2.5])
        with patch("src.algorithms.jps.perf_counter", side_effect=lambda: next(clock, 3.0)):
            res = jps.solve(
                grid,
                (0, 0),
                (24, 24),
                budget=Budget(max_evals=10_000, max_time=1.0),
            )
        self.assertFalse(res.success)
        self.assertEqual(res.path, [])
        self.assertTrue(math.isinf(res.length))
        self.assertEqual(res.stop_reason, "max_time")


class TestJPSMovingAIIntegration(unittest.TestCase):
    def test_tiny_fixture_matches_scenario_optimal(self) -> None:
        map_path = REPO_ROOT / "tests" / "fixtures" / "tiny.map"
        scen_path = REPO_ROOT / "tests" / "fixtures" / "tiny.map.scen"
        grid = load_map(map_path)
        cases = load_scen(scen_path)
        for case in cases:
            res = jps.solve(grid, case.start, case.goal)
            assert_valid_grid_path(self, grid, case.start, case.goal, res)
            self.assertTrue(
                math.isclose(res.length, case.optimal_length, abs_tol=1e-6, rel_tol=1e-9),
            )

    def test_experiment_runner_with_jps(self) -> None:
        map_path = REPO_ROOT / "tests" / "fixtures" / "tiny.map"
        scen_path = REPO_ROOT / "tests" / "fixtures" / "tiny.map.scen"
        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            config_path = temp / "jps_smoke.json"
            output_csv = temp / "jps_smoke.csv"
            config = {
                "instances": [
                    {
                        "family": "fixture",
                        "map": str(map_path),
                        "scen": str(scen_path),
                        "case_ids": [0],
                    }
                ],
                "solvers": [{"algorithm": "jps", "params": {}}],
                "budget": {"max_evals": 10000, "max_time": 5.0},
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            run_experiments(config_path, output_csv, isolate=False)
            with output_csv.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, list(CSV_COLUMNS))
                rows = list(reader)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["algorithm"], "jps")
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["valid"], "True")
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
                res = jps.solve(grid, case.start, case.goal)
                assert_valid_grid_path(self, grid, case.start, case.goal, res)
                self.assertTrue(
                    math.isclose(res.length, case.optimal_length, abs_tol=1e-6, rel_tol=1e-9),
                    f"Case {case.case_id}: expected {case.optimal_length}, got {res.length}",
                )


if __name__ == "__main__":
    unittest.main()
