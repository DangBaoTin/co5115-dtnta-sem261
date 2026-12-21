"""Unit tests for src/algorithms/aco.py (Owner: P3)."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.run import CSV_COLUMNS, run_experiments
from src.algorithms import aco, astar
from src.core.grid import DIAGONAL_COST, STRAIGHT_COST, Grid
from src.core.heuristics import octile
from src.core.movingai import load_map, load_scen
from src.core.result import Budget, Cell, Solver, get_algorithm


def _make_open_grid(width: int, height: int) -> Grid:
    return Grid.from_strings(["." * width for _ in range(height)])


def _assert_valid_grid_path(
    test_case: unittest.TestCase,
    grid: Grid,
    path: list[Cell],
    start: Cell,
    goal: Cell,
    reported_length: float,
) -> None:
    test_case.assertTrue(path, "Expected a non-empty path")
    test_case.assertEqual(path[0], start)
    test_case.assertEqual(path[-1], goal)

    step_costs: list[float] = []
    for a, b in zip(path, path[1:]):
        test_case.assertTrue(grid.is_free(a), f"Cell {a} is not free")
        test_case.assertTrue(grid.is_free(b), f"Cell {b} is not free")
        neighbours = dict(grid.neighbours(a))
        test_case.assertIn(
            b,
            neighbours,
            f"Illegal step {a} -> {b} (not 8-connected or cuts a corner)",
        )
        step_costs.append(neighbours[b])

    recomputed = math.fsum(step_costs)
    test_case.assertAlmostEqual(reported_length, recomputed, places=9)


class TestACOContractAndEdgeCases(unittest.TestCase):
    def test_registered_solver_matches_protocol(self) -> None:
        solver = get_algorithm("aco")
        self.assertIs(solver, aco.solve)
        self.assertIsInstance(solver, Solver)

    def test_blocked_or_out_of_bounds_endpoints(self) -> None:
        grid = Grid.from_strings(["...", ".#.", "..."])
        for start, goal in [
            ((1, 1), (2, 2)),
            ((0, 0), (1, 1)),
            ((-1, 0), (2, 2)),
            ((0, 0), (3, 0)),
        ]:
            with self.subTest(start=start, goal=goal):
                res = aco.solve(grid, start, goal, seed=0, budget=Budget(max_evals=20))
                self.assertFalse(res.success)
                self.assertEqual(res.path, [])
                self.assertTrue(math.isinf(res.length))
                self.assertEqual(res.evaluations, 0)
                self.assertEqual(res.stop_reason, "no_solution")

    def test_same_cell_free_returns_zero_length(self) -> None:
        grid = _make_open_grid(4, 4)
        res = aco.solve(grid, (2, 1), (2, 1), seed=0, budget=Budget(max_evals=20))
        self.assertTrue(res.success)
        self.assertEqual(res.path, [(2, 1)])
        self.assertEqual(res.length, 0.0)
        self.assertEqual(res.evaluations, 0)
        self.assertEqual(res.nodes_expanded, 0)
        self.assertEqual(res.stop_reason, "solved")
        self.assertEqual(len(res.history), 1)
        self.assertEqual(res.history[0][1], 0.0)

    def test_unreachable_goal_returns_failure(self) -> None:
        grid = Grid.from_strings(
            [
                "..#..",
                "..#..",
                "..#..",
            ]
        )
        res = aco.solve(
            grid,
            (0, 1),
            (4, 1),
            seed=3,
            budget=Budget(max_evals=40, max_time=2.0),
            num_ants=10,
        )
        self.assertFalse(res.success)
        self.assertEqual(res.path, [])
        self.assertTrue(math.isinf(res.length))
        self.assertEqual(res.evaluations, 40)
        self.assertEqual(res.stop_reason, "max_evals")
        self.assertEqual(res.history, [])

    def test_invalid_parameters_raise(self) -> None:
        grid = _make_open_grid(4, 4)
        budget = Budget(max_evals=10)
        bad_kwargs_list = [
            {"alpha": -1.0},
            {"alpha": True},
            {"beta": -0.5},
            {"rho": 0.0},
            {"rho": 1.0},
            {"num_ants": 0},
            {"tau_min": 0.0},
            {"tau_min": 1.0, "tau_max": 1.0},
            {"q": 0.0},
            {"max_steps": 0},
            {"deposit_strategy": "unknown"},
            {"trace_interval": 0},
            {"initial_pheromone": np.ones((2, 2, 8))},
            {"initial_pheromone": np.full((4, 4, 8), np.nan)},
            {"hint_fn": np.ones((2, 2))},
            {"hint_fn": 123},
            {"local_search_fn": "not_callable"},
        ]
        for bad_kwargs in bad_kwargs_list:
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises((ValueError, TypeError)):
                    aco.solve(grid, (0, 0), (3, 3), seed=0, budget=budget, **bad_kwargs)

        with self.assertRaises(ValueError):
            aco.solve(
                grid,
                (0, 0),
                (3, 3),
                seed=0,
                budget=Budget(max_evals=None, max_time=None),
            )


class TestACODeterminismAndValidity(unittest.TestCase):
    def test_deterministic_with_same_seed(self) -> None:
        grid = Grid.from_strings(
            [
                "........",
                "..####..",
                "........",
                "....##..",
                "........",
            ]
        )
        budget = Budget(max_evals=100, max_time=5.0)
        res1 = aco.solve(grid, (0, 0), (7, 4), seed=42, budget=budget, num_ants=10)
        res2 = aco.solve(grid, (0, 0), (7, 4), seed=42, budget=budget, num_ants=10)

        self.assertEqual(res1.success, res2.success)
        self.assertEqual(res1.path, res2.path)
        self.assertEqual(res1.length, res2.length)
        self.assertEqual(res1.evaluations, res2.evaluations)
        self.assertEqual(res1.stop_reason, res2.stop_reason)
        self.assertEqual(
            [cost for _, cost in res1.history],
            [cost for _, cost in res2.history],
        )

    def test_no_corner_cutting_and_valid_path(self) -> None:
        grid = Grid.from_strings(
            [
                "..#..",
                ".#...",
                ".....",
                "...#.",
                "..#..",
            ]
        )
        res = aco.solve(
            grid,
            (0, 0),
            (4, 4),
            seed=7,
            budget=Budget(max_evals=200, max_time=5.0),
            num_ants=20,
        )
        self.assertTrue(res.success)
        _assert_valid_grid_path(self, grid, res.path, (0, 0), (4, 4), res.length)

    def test_remove_loops_shortens_detour_and_keeps_validity(self) -> None:
        grid = _make_open_grid(4, 4)

        def get_nbs(cell: Cell) -> list[tuple[Cell, int]]:
            cx, cy = cell
            return [
                (nb, aco.DELTA_TO_DIR[(nb[0] - cx, nb[1] - cy)])
                for nb, _ in grid.neighbours(cell)
            ]

        winding = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 2), (1, 2)]
        cleaned = aco._remove_loops(winding, get_nbs)
        # (0, 0) jumps to furthest neighbour (0, 1) at idx 3, then diagonal to (1, 2).
        self.assertEqual(cleaned, [(0, 0), (0, 1), (1, 2)])
        _assert_valid_grid_path(
            self,
            grid,
            cleaned,
            (0, 0),
            (1, 2),
            aco._compute_path_length(cleaned),
        )


class TestACOSanityBoundsAndBudget(unittest.TestCase):
    def test_tiny_open_map_finds_optimal_path(self) -> None:
        grid = _make_open_grid(10, 10)
        start, goal = (0, 0), (9, 9)
        expected_opt = octile(start, goal)

        res = aco.solve(
            grid,
            start,
            goal,
            seed=0,
            budget=Budget(max_evals=400, max_time=5.0),
            num_ants=20,
            alpha=1.0,
            beta=2.0,
            rho=0.1,
        )
        self.assertTrue(res.success)
        _assert_valid_grid_path(self, grid, res.path, start, goal, res.length)
        self.assertAlmostEqual(res.length, expected_opt, places=6)
        self.assertGreaterEqual(len(res.history), 1)
        # History costs must be strictly decreasing.
        costs = [c for _, c in res.history]
        self.assertEqual(costs, sorted(costs, reverse=True))
        self.assertEqual(len(costs), len(set(costs)))

    def test_beta_zero_ablation_and_global_best_deposit(self) -> None:
        grid = _make_open_grid(6, 6)
        res = aco.solve(
            grid,
            (0, 0),
            (5, 5),
            seed=1,
            budget=Budget(max_evals=200, max_time=5.0),
            num_ants=20,
            beta=0.0,
            deposit_strategy="global_best",
        )
        self.assertTrue(res.success)
        _assert_valid_grid_path(self, grid, res.path, (0, 0), (5, 5), res.length)

    def test_mmas_pheromone_bounds_and_trace(self) -> None:
        grid = _make_open_grid(8, 8)
        tau_min, tau_max = 0.05, 2.5
        res = aco.solve(
            grid,
            (0, 0),
            (7, 7),
            seed=5,
            budget=Budget(max_evals=100, max_time=5.0),
            num_ants=10,
            tau_min=tau_min,
            tau_max=tau_max,
            q=50.0,
            record_trace=True,
            trace_interval=2,
        )
        self.assertIsNotNone(res.trace)
        assert res.trace is not None
        self.assertEqual(len(res.trace), 5)  # 10 iterations / interval 2
        for snap in res.trace:
            self.assertGreaterEqual(snap["tau_min"], tau_min - 1e-12)
            self.assertLessEqual(snap["tau_max"], tau_max + 1e-12)
            self.assertEqual(snap["pheromone"].shape, (grid.height, grid.width))

    def test_budget_max_evals_enforced(self) -> None:
        grid = _make_open_grid(8, 8)
        res = aco.solve(
            grid,
            (0, 0),
            (7, 7),
            seed=0,
            budget=Budget(max_evals=15, max_time=10.0),
            num_ants=20,
        )
        self.assertEqual(res.evaluations, 15)
        self.assertEqual(res.stop_reason, "max_evals")

    def test_budget_max_time_enforced(self) -> None:
        grid = _make_open_grid(30, 30)
        res = aco.solve(
            grid,
            (0, 0),
            (29, 29),
            seed=0,
            budget=Budget(max_evals=1_000_000, max_time=0.03),
            num_ants=20,
        )
        self.assertEqual(res.stop_reason, "max_time")
        self.assertLess(res.runtime, 0.5)


class TestACOPluginSlots(unittest.TestCase):
    def test_hint_fn_callable_and_array_slots(self) -> None:
        grid = _make_open_grid(6, 6)
        start, goal = (0, 0), (5, 5)
        call_count = 0

        def custom_hint(cell: Cell, g: Cell) -> float:
            nonlocal call_count
            call_count += 1
            if cell == (0, 1):
                return math.inf  # Verify inf handling
            return octile(cell, g)

        res_callable = aco.solve(
            grid,
            start,
            goal,
            seed=3,
            budget=Budget(max_evals=80, max_time=5.0),
            num_ants=10,
            hint_fn=custom_hint,
        )
        self.assertGreater(call_count, 0)
        self.assertTrue(res_callable.success)
        _assert_valid_grid_path(
            self, grid, res_callable.path, start, goal, res_callable.length
        )

        # 2D (H, W) distance array fast path.
        dist_map = np.zeros((grid.height, grid.width), dtype=np.float64)
        for y in range(grid.height):
            for x in range(grid.width):
                dist_map[y, x] = octile((x, y), goal)
        dist_map[1, 0] = math.inf

        res_array = aco.solve(
            grid,
            start,
            goal,
            seed=3,
            budget=Budget(max_evals=80, max_time=5.0),
            num_ants=10,
            hint_fn=dist_map,
        )
        self.assertEqual(res_array.path, res_callable.path)
        self.assertEqual(res_array.length, res_callable.length)

    def test_initial_pheromone_copied_and_clamped(self) -> None:
        grid = _make_open_grid(6, 6)
        seed_tau = np.full((grid.height, grid.width, 8), 100.0, dtype=np.float64)
        seed_tau[0, 0, 0] = -5.0
        snapshot_before = seed_tau.copy()

        res = aco.solve(
            grid,
            (0, 0),
            (5, 5),
            seed=2,
            budget=Budget(max_evals=40, max_time=5.0),
            num_ants=10,
            tau_min=0.05,
            tau_max=1.5,
            initial_pheromone=seed_tau,
            record_trace=True,
        )
        # Caller's array must never be mutated in place.
        np.testing.assert_array_equal(seed_tau, snapshot_before)
        assert res.trace is not None
        for snap in res.trace:
            self.assertGreaterEqual(snap["tau_min"], 0.05 - 1e-12)
            self.assertLessEqual(snap["tau_max"], 1.5 + 1e-12)

    def test_local_search_fn_slot_invoked_and_improves_path(self) -> None:
        grid = Grid.from_strings(
            [
                "......",
                ".####.",
                "......",
                "......",
            ]
        )
        start, goal = (0, 0), (5, 3)
        optimal_res = astar.solve(grid, start, goal)
        self.assertTrue(optimal_res.success)

        calls = 0

        def repair_with_astar(path: list[Cell]) -> list[Cell]:
            nonlocal calls
            calls += 1
            return list(optimal_res.path)

        res = aco.solve(
            grid,
            start,
            goal,
            seed=4,
            budget=Budget(max_evals=100, max_time=5.0),
            num_ants=10,
            local_search_fn=repair_with_astar,
        )
        self.assertTrue(res.success)
        self.assertGreater(calls, 0)
        self.assertAlmostEqual(res.length, optimal_res.length, places=9)
        _assert_valid_grid_path(self, grid, res.path, start, goal, res.length)

    def test_none_slots_match_plain_aco_exactly(self) -> None:
        grid = _make_open_grid(7, 7)
        budget = Budget(max_evals=60, max_time=5.0)
        plain = aco.solve(grid, (0, 0), (6, 6), seed=11, budget=budget, num_ants=10)
        explicit_none = aco.solve(
            grid,
            (0, 0),
            (6, 6),
            seed=11,
            budget=budget,
            num_ants=10,
            hint_fn=None,
            initial_pheromone=None,
            local_search_fn=None,
        )
        self.assertEqual(plain.path, explicit_none.path)
        self.assertEqual(plain.length, explicit_none.length)
        self.assertEqual(plain.evaluations, explicit_none.evaluations)


class TestACOIntegration(unittest.TestCase):
    def test_tiny_fixture_and_runner_smoke(self) -> None:
        fixture_map = Path("tests/fixtures/tiny.map")
        fixture_scen = Path("tests/fixtures/tiny.map.scen")
        grid = load_map(fixture_map)
        scenarios = load_scen(fixture_scen)
        case = scenarios[0]

        res = aco.solve(
            grid,
            case.start,
            case.goal,
            seed=0,
            budget=Budget(max_evals=200, max_time=5.0),
            num_ants=20,
        )
        self.assertTrue(res.success)
        _assert_valid_grid_path(
            self, grid, res.path, case.start, case.goal, res.length
        )
        self.assertAlmostEqual(res.length, case.optimal_length, places=6)

        # Verify end-to-end compatibility with P5's benchmark runner.
        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "aco_smoke.csv"
            config = {
                "benchmark": "aco_smoke",
                "budget": {"max_evals": 100, "max_time": 2.0},
                "instances": [
                    {
                        "family": "fixture",
                        "map": str(fixture_map.resolve()),
                        "case_ids": [0],
                    }
                ],
                "solvers": [
                    {"algorithm": "astar", "params": {"w": 1}},
                    {"algorithm": "aco", "seeds": [0, 1]},
                ],
            }
            config_path = Path(tmpdir) / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            run_experiments(config_path, out_csv, isolate=False)
            with out_csv.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, list(CSV_COLUMNS))
                rows = list(reader)

            aco_rows = [r for r in rows if r["algorithm"] == "aco"]
            self.assertEqual(len(aco_rows), 2)
            for row in aco_rows:
                self.assertEqual(row["status"], "ok")
                self.assertEqual(row["valid"], "True")


if __name__ == "__main__":
    unittest.main()
