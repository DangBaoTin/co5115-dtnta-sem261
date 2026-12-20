"""Unit tests for src/algorithms/theta_star.py (Owner: P2)."""

from __future__ import annotations

import heapq
import math
import random
import unittest

from src.algorithms import astar, theta_star
from src.core import Budget, Grid, get_algorithm
from src.core.geometry import is_valid_path, line_of_sight, path_length

COUNTEREXAMPLE = ["#...#", "..#..", ".#...", ".#..#"]
CE_START, CE_GOAL = (3, 2), (0, 1)

def visibility_optimum(grid: Grid, start, goal) -> float:
    """True any-angle shortest length: Dijkstra over all mutually visible free cells."""
    cells = [
        (x, y) for y in range(grid.height) for x in range(grid.width) if grid.is_free((x, y))
    ]
    dist = {start: 0.0}
    heap = [(0.0, start)]
    done = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        if u == goal:
            return d
        done.add(u)
        for v in cells:
            if v not in done and line_of_sight(grid, u, v):
                nd = d + math.hypot(v[0] - u[0], v[1] - u[1])
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    heapq.heappush(heap, (nd, v))
    return math.inf


def random_grid(rng: random.Random, width: int, height: int, density: float) -> Grid:
    rows = [
        "".join("#" if rng.random() < density else "." for _ in range(width))
        for _ in range(height)
    ]
    return Grid.from_strings(rows)


class TestThetaStarBasics(unittest.TestCase):
    def test_registered(self) -> None:
        self.assertIs(get_algorithm("theta_star"), theta_star.solve)

    def test_empty_map_gives_straight_line(self) -> None:
        grid = Grid.from_strings(["........"] * 6)
        result = theta_star.solve(grid, (0, 0), (7, 3))
        self.assertTrue(result.success)
        self.assertEqual(result.path, [(0, 0), (7, 3)])
        self.assertAlmostEqual(result.length, math.hypot(7, 3))
        self.assertEqual(result.stop_reason, "solved")

    def test_goes_around_wall(self) -> None:
        grid = Grid.from_strings([".....", ".###.", "....."])
        result = theta_star.solve(grid, (0, 1), (4, 1))
        self.assertTrue(result.success)
        self.assertTrue(is_valid_path(grid, result.path))
        self.assertAlmostEqual(result.length, path_length(result.path))
        self.assertEqual(result.path[0], (0, 1))
        self.assertEqual(result.path[-1], (4, 1))

    def test_same_cell(self) -> None:
        grid = Grid.from_strings(["..."])
        result = theta_star.solve(grid, (1, 0), (1, 0))
        self.assertTrue(result.success)
        self.assertEqual(result.path, [(1, 0)])
        self.assertEqual(result.length, 0.0)

    def test_no_path_and_blocked_endpoints(self) -> None:
        grid = Grid.from_strings(["..#..", "..#..", "..#.."])
        result = theta_star.solve(grid, (0, 0), (4, 0))
        self.assertFalse(result.success)
        self.assertEqual(result.path, [])
        self.assertEqual(result.length, math.inf)
        self.assertEqual(result.stop_reason, "no_solution")
        self.assertFalse(theta_star.solve(grid, (2, 0), (0, 0)).success)

    def test_no_corner_cutting(self) -> None:
        # The only diagonal gap is between two touching walls: no path exists.
        grid = Grid.from_strings([".#", "#."])
        self.assertFalse(theta_star.solve(grid, (0, 0), (1, 1)).success)

    def test_trace_and_counters(self) -> None:
        grid = Grid.from_strings([".....", ".###.", "....."])
        result = theta_star.solve(grid, (0, 1), (4, 1), record_trace=True)
        self.assertEqual(len(result.trace), result.nodes_expanded)
        self.assertEqual(result.trace[0], (0, 1))
        self.assertIsNone(theta_star.solve(grid, (0, 1), (4, 1)).trace)
        self.assertEqual(len(result.history), 1)

    def test_heuristic_option(self) -> None:
        grid = Grid.from_strings(["......"] * 4)
        for name in ("euclidean", "octile", "zero"):
            self.assertTrue(theta_star.solve(grid, (0, 0), (5, 3), heuristic=name).success)
        with self.assertRaises(ValueError):
            theta_star.solve(grid, (0, 0), (5, 3), heuristic="manhattan")

    def test_budget_accepted(self) -> None:
        grid = Grid.from_strings(["....."] * 5)
        result = theta_star.solve(grid, (0, 0), (4, 4), budget=Budget(max_evals=10, max_time=5.0))
        self.assertTrue(result.success)


class TestThetaStarQuality(unittest.TestCase):
    def test_counterexample_is_not_optimal(self) -> None:
        grid = Grid.from_strings(COUNTEREXAMPLE)
        result = theta_star.solve(grid, CE_START, CE_GOAL)
        self.assertAlmostEqual(result.length, 6.0)
        self.assertEqual(result.path, [(3, 2), (3, 0), (1, 0), (1, 1), (0, 1)])
        self.assertAlmostEqual(visibility_optimum(grid, CE_START, CE_GOAL), 3 + math.sqrt(5))

    def test_valid_and_between_optimum_and_astar(self) -> None:
        rng = random.Random(7)
        checked = 0
        for _ in range(150):
            grid = random_grid(rng, rng.randint(5, 12), rng.randint(5, 12), 0.25)
            free = [
                (x, y) for y in range(grid.height) for x in range(grid.width)
                if grid.is_free((x, y))
            ]
            if len(free) < 2:
                continue
            start, goal = rng.sample(free, 2)
            result = theta_star.solve(grid, start, goal)
            reference = astar.solve(grid, start, goal)
            self.assertEqual(result.success, reference.success)
            if not result.success:
                continue
            checked += 1
            self.assertTrue(is_valid_path(grid, result.path))
            self.assertAlmostEqual(result.length, path_length(result.path))
            optimum = visibility_optimum(grid, start, goal)
            self.assertGreaterEqual(result.length, optimum - 1e-9)
            # Not a theorem: Theta* is not proven never to exceed 8-connected A*.
            # It holds on these fixed seeds and guards against regressions.
            self.assertLessEqual(result.length, reference.length + 1e-9)
        self.assertGreater(checked, 50)


if __name__ == "__main__":
    unittest.main()
