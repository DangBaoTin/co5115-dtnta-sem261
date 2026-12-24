"""Unit tests for src/core/geometry.py (Owner: P2)."""

from __future__ import annotations

import math
import random
import unittest

from src.core import Grid
from src.core.geometry import (
    count_turns,
    is_valid_path,
    line_of_sight,
    path_length,
    total_turning_angle,
)

SQRT2 = math.sqrt(2.0)


class TestLineOfSight(unittest.TestCase):
    def test_clear_lines_on_empty_map(self) -> None:
        grid = Grid.from_strings(["....."] * 5)
        self.assertTrue(line_of_sight(grid, (0, 0), (4, 0)))
        self.assertTrue(line_of_sight(grid, (0, 0), (0, 4)))
        self.assertTrue(line_of_sight(grid, (0, 0), (4, 4)))
        self.assertTrue(line_of_sight(grid, (0, 4), (4, 1)))
        self.assertTrue(line_of_sight(grid, (2, 2), (2, 2)))

    def test_symmetric(self) -> None:
        grid = Grid.from_strings(["....", ".#..", "...."])
        for a, b in [((0, 0), (3, 2)), ((0, 2), (3, 0)), ((0, 1), (3, 1))]:
            self.assertEqual(line_of_sight(grid, a, b), line_of_sight(grid, b, a))

    def test_blocked_by_wall_in_the_middle(self) -> None:
        grid = Grid.from_strings(["..#..", ".....", "....."])
        self.assertFalse(line_of_sight(grid, (0, 0), (4, 0)))
        self.assertTrue(line_of_sight(grid, (0, 1), (4, 1)))

    def test_shallow_line_crosses_expected_cells(self) -> None:
        # Segment (0,0)->(2,1) crosses (0,0), (1,0), (1,1), (2,1) and no grid corner.
        self.assertFalse(line_of_sight(Grid.from_strings([".#.", "..."]), (0, 0), (2, 1)))
        self.assertFalse(line_of_sight(Grid.from_strings(["...", ".#."]), (0, 0), (2, 1)))
        self.assertTrue(line_of_sight(Grid.from_strings(["..#", "#.."]), (0, 0), (2, 1)))

    def test_touching_one_wall_corner_is_blocked(self) -> None:
        # Segment (0,2)->(2,0) passes the grid corner shared with wall cell (0,1).
        grid = Grid.from_strings(["...", "#..", "..."])
        self.assertFalse(line_of_sight(grid, (0, 2), (2, 0)))
        self.assertFalse(line_of_sight(grid, (0, 2), (1, 1)))

    def test_squeezing_between_diagonal_walls_is_blocked(self) -> None:
        # Walls (0,1) and (1,2) touch at the corner the segment passes through.
        grid = Grid.from_strings(["...", "#..", ".#."])
        self.assertFalse(line_of_sight(grid, (0, 2), (2, 0)))

    def test_endpoint_wall_or_out_of_bounds(self) -> None:
        grid = Grid.from_strings([".#", ".."])
        self.assertFalse(line_of_sight(grid, (0, 0), (1, 0)))
        self.assertFalse(line_of_sight(grid, (0, 0), (5, 0)))
        self.assertFalse(line_of_sight(grid, (-1, 0), (0, 0)))

    def test_matches_grid_neighbours_on_adjacent_cells(self) -> None:
        rng = random.Random(0)
        for _ in range(200):
            rows = [
                "".join("#" if rng.random() < 0.3 else "." for _ in range(8))
                for _ in range(8)
            ]
            grid = Grid.from_strings(rows)
            for y in range(8):
                for x in range(8):
                    u = (x, y)
                    if not grid.is_free(u):
                        continue
                    legal = {v for v, _ in grid.neighbours(u)}
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            v = (x + dx, y + dy)
                            if (dx or dy) and grid.is_free(v):
                                self.assertEqual(
                                    line_of_sight(grid, u, v), v in legal, (rows, u, v)
                                )


class TestPathLength(unittest.TestCase):
    def test_known_lengths(self) -> None:
        self.assertEqual(path_length([]), 0.0)
        self.assertEqual(path_length([(3, 3)]), 0.0)
        self.assertAlmostEqual(path_length([(0, 0), (1, 0), (2, 0)]), 2.0)
        self.assertAlmostEqual(path_length([(0, 0), (1, 1), (2, 2)]), 2 * SQRT2)
        self.assertAlmostEqual(path_length([(0, 0), (3, 4)]), 5.0)
        self.assertAlmostEqual(path_length([(0, 0), (3, 4), (3, 0)]), 9.0)


class TestIsValidPath(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = Grid.from_strings([".....", ".###.", "....."])

    def test_valid_grid_and_any_angle_paths(self) -> None:
        self.assertTrue(is_valid_path(self.grid, [(0, 0)]))
        self.assertTrue(is_valid_path(self.grid, [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]))
        self.assertTrue(is_valid_path(self.grid, [(0, 0), (4, 0), (4, 2)]))

    def test_rejects_wall_crossing_and_bad_input(self) -> None:
        self.assertFalse(is_valid_path(self.grid, []))
        self.assertFalse(is_valid_path(self.grid, [(0, 0), (4, 2)]))
        self.assertFalse(is_valid_path(self.grid, [(0, 0), (2, 1), (4, 2)]))
        self.assertFalse(is_valid_path(self.grid, [(0, 0), (9, 0)]))
        self.assertFalse(is_valid_path(self.grid, [(0.0, 0.0), (1, 0)]))

    def test_rejects_corner_cutting_step(self) -> None:
        grid = Grid.from_strings(["..", "#."])
        self.assertFalse(is_valid_path(grid, [(0, 0), (1, 1)]))
        self.assertTrue(is_valid_path(grid, [(0, 0), (1, 0), (1, 1)]))

    def test_accepts_every_astar_path(self) -> None:
        from src.algorithms import astar

        rng = random.Random(1)
        for _ in range(50):
            rows = [
                "".join("#" if rng.random() < 0.25 else "." for _ in range(10))
                for _ in range(10)
            ]
            grid = Grid.from_strings(rows)
            free = [(x, y) for y in range(10) for x in range(10) if grid.is_free((x, y))]
            if len(free) < 2:
                continue
            start, goal = rng.sample(free, 2)
            result = astar.solve(grid, start, goal)
            if result.success:
                self.assertTrue(is_valid_path(grid, result.path))
                self.assertAlmostEqual(path_length(result.path), result.length)


class TestSmoothness(unittest.TestCase):
    def test_straight_line_has_no_turns(self) -> None:
        path = [(0, 0), (1, 0), (2, 0), (3, 0)]
        self.assertEqual(count_turns(path), 0)
        self.assertEqual(total_turning_angle(path), 0.0)

    def test_l_shape(self) -> None:
        path = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]
        self.assertEqual(count_turns(path), 1)
        self.assertAlmostEqual(total_turning_angle(path), math.pi / 2)

    def test_zig_zag(self) -> None:
        path = [(0, 0), (1, 0), (2, 1), (3, 1), (4, 2)]
        self.assertEqual(count_turns(path), 3)
        self.assertAlmostEqual(total_turning_angle(path), 3 * math.pi / 4)

    def test_reversal_and_repeated_vertex(self) -> None:
        self.assertEqual(count_turns([(0, 0), (2, 0), (1, 0)]), 1)
        self.assertAlmostEqual(total_turning_angle([(0, 0), (2, 0), (1, 0)]), math.pi)
        self.assertEqual(count_turns([(0, 0), (1, 0), (1, 0), (2, 0)]), 0)

    def test_short_paths(self) -> None:
        self.assertEqual(count_turns([]), 0)
        self.assertEqual(count_turns([(0, 0), (5, 5)]), 0)
        self.assertEqual(total_turning_angle([(0, 0)]), 0.0)


if __name__ == "__main__":
    unittest.main()
