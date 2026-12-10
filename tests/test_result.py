"""Unit tests for the shared Result/Budget/Solver contract and algorithm registry."""

from __future__ import annotations

import dataclasses
import inspect
import math
import unittest

from src.core.grid import Grid
from src.core.result import (
    _ALGORITHM_REGISTRY,
    Budget,
    Result,
    Solver,
    get_algorithm,
    list_algorithms,
    register_algorithm,
)


class TestBudget(unittest.TestCase):
    def test_defaults(self) -> None:
        budget = Budget()
        self.assertEqual(budget.max_evals, 10_000)
        self.assertEqual(budget.max_time, 5.0)

    def test_custom_and_none_values(self) -> None:
        budget = Budget(max_evals=500, max_time=None)
        self.assertEqual(budget.max_evals, 500)
        self.assertIsNone(budget.max_time)

        unbounded = Budget(max_evals=None, max_time=None)
        self.assertIsNone(unbounded.max_evals)
        self.assertIsNone(unbounded.max_time)

    def test_frozen(self) -> None:
        budget = Budget()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            budget.max_evals = 42  # type: ignore[misc]

    def test_invalid_values_raise(self) -> None:
        for bad_evals in (0, -1, -100):
            with self.assertRaises(ValueError):
                Budget(max_evals=bad_evals)
        for bad_time in (0.0, -0.5, -10.0):
            with self.assertRaises(ValueError):
                Budget(max_time=bad_time)


class TestResult(unittest.TestCase):
    def test_defaults(self) -> None:
        result = Result()
        self.assertEqual(result.path, [])
        self.assertFalse(result.success)
        self.assertTrue(math.isinf(result.length))
        self.assertEqual(result.runtime, 0.0)
        self.assertEqual(result.nodes_expanded, 0)
        self.assertEqual(result.evaluations, 0)
        self.assertEqual(result.history, [])
        self.assertIsNone(result.trace)

    def test_mutable_defaults_are_independent(self) -> None:
        r1 = Result()
        r2 = Result()
        r1.path.append((0, 0))
        r1.history.append((0.1, 1.0))
        self.assertEqual(r2.path, [])
        self.assertEqual(r2.history, [])


class TestAlgorithmRegistryAndCommonShape(unittest.TestCase):
    EXPECTED_ALGORITHMS = [
        "aco",
        "astar",
        "hybrid_aco_astar",
        "jps",
        "theta_star",
    ]

    def test_list_algorithms(self) -> None:
        self.assertEqual(list_algorithms(), self.EXPECTED_ALGORITHMS)

    def test_unknown_algorithm_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            get_algorithm("nonexistent_algorithm")

    def test_all_registered_solvers_match_common_shape(self) -> None:
        dummy_grid = Grid(1, 1, [[True]])
        budget = Budget(max_evals=10_000, max_time=5.0)

        for name in self.EXPECTED_ALGORITHMS:
            with self.subTest(algorithm=name):
                solver = get_algorithm(name)
                self.assertIsInstance(solver, Solver)

                sig = inspect.signature(solver)
                bound_kw = sig.bind(dummy_grid, (0, 0), (0, 0), seed=7, budget=budget)
                self.assertEqual(bound_kw.arguments["seed"], 7)
                self.assertIs(bound_kw.arguments["budget"], budget)

                bound_min = sig.bind(dummy_grid, (0, 0), (0, 0))
                self.assertIs(bound_min.arguments["grid"], dummy_grid)

                try:
                    result = solver(dummy_grid, (0, 0), (0, 0), seed=7, budget=budget)
                except NotImplementedError:
                    continue
                self.assertIsInstance(result, Result)

    def test_register_custom_solver(self) -> None:
        def fake_solver(
            grid: Grid,
            start: tuple[int, int],
            goal: tuple[int, int],
            seed: int = 0,
            budget: Budget | None = None,
        ) -> Result:
            return Result(
                path=[start, goal],
                success=True,
                length=1.0,
                runtime=0.001,
                nodes_expanded=1,
                evaluations=1,
                history=[(0.001, 1.0)],
            )

        name = "_test_dummy_solver"
        self.addCleanup(lambda: _ALGORITHM_REGISTRY.pop(name, None))
        register_algorithm(name, fake_solver)

        solver = get_algorithm(name)
        res = solver(Grid(2, 1, [[True, True]]), (0, 0), (1, 0), seed=7, budget=Budget())
        self.assertTrue(res.success)
        self.assertEqual(res.path, [(0, 0), (1, 0)])
        self.assertEqual(res.length, 1.0)


if __name__ == "__main__":
    unittest.main()
