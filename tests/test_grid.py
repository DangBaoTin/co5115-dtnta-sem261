"""Unit tests for src/core/grid.py (Owner: P1)."""

from __future__ import annotations

import math
import unittest

from src.core import Grid
from src.core.grid import DIAGONAL_COST, STRAIGHT_COST


class TestGridConstruction(unittest.TestCase):
    def test_init_valid_and_defensive_copy(self) -> None:
        raw = [[True, False], [True, True]]
        grid = Grid(2, 2, raw)
        self.assertEqual(grid.width, 2)
        self.assertEqual(grid.height, 2)

        # Mutating caller's list must not mutate the grid.
        raw[0][0] = False
        self.assertTrue(grid.is_free((0, 0)))
        self.assertFalse(grid.is_free((1, 0)))

    def test_init_invalid_dimensions_raise(self) -> None:
        with self.assertRaises(ValueError):
            Grid(0, 1, [[]])
        with self.assertRaises(ValueError):
            Grid(1, 0, [])
        with self.assertRaises(ValueError):
            Grid(-2, 2, [[True, True], [True, True]])

    def test_init_mismatched_shape_raises(self) -> None:
        with self.assertRaises(ValueError):
            Grid(2, 2, [[True, True]])
        with self.assertRaises(ValueError):
            Grid(2, 2, [[True, True], [True]])

    def test_from_strings_team_guide_example(self) -> None:
        grid = Grid.from_strings(["..#", "...", "#.."])
        self.assertEqual(grid.width, 3)
        self.assertEqual(grid.height, 3)
        self.assertTrue(grid.is_free((0, 0)))
        self.assertTrue(grid.is_free((1, 0)))
        self.assertFalse(grid.is_free((2, 0)))
        self.assertFalse(grid.is_free((0, 2)))
        self.assertTrue(grid.is_free((2, 2)))

    def test_from_strings_movingai_chars_and_crlf(self) -> None:
        grid = Grid.from_strings([".G@O\r\n", "T#..\n"])
        self.assertEqual(grid.width, 4)
        self.assertEqual(grid.height, 2)
        # Row 0: '.' and 'G' free; '@' and 'O' walls
        self.assertTrue(grid.is_free((0, 0)))
        self.assertTrue(grid.is_free((1, 0)))
        self.assertFalse(grid.is_free((2, 0)))
        self.assertFalse(grid.is_free((3, 0)))
        # Row 1: 'T' and '#' walls; '.' free
        self.assertFalse(grid.is_free((0, 1)))
        self.assertFalse(grid.is_free((1, 1)))
        self.assertTrue(grid.is_free((2, 1)))
        self.assertTrue(grid.is_free((3, 1)))

    def test_from_strings_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            Grid.from_strings([])
        with self.assertRaises(ValueError):
            Grid.from_strings([""])
        with self.assertRaises(ValueError):
            Grid.from_strings(["..", "..."])
        with self.assertRaises(ValueError):
            Grid.from_strings(["..X", "..."])


class TestGridBoundsAndHelpers(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = Grid.from_strings([
            "..#",
            "...",
        ])

    def test_in_bounds(self) -> None:
        self.assertTrue(self.grid.in_bounds((0, 0)))
        self.assertTrue(self.grid.in_bounds((2, 1)))
        self.assertFalse(self.grid.in_bounds((-1, 0)))
        self.assertFalse(self.grid.in_bounds((0, -1)))
        self.assertFalse(self.grid.in_bounds((3, 0)))
        self.assertFalse(self.grid.in_bounds((0, 2)))

    def test_is_free(self) -> None:
        self.assertTrue(self.grid.is_free((0, 0)))
        self.assertFalse(self.grid.is_free((2, 0)))
        self.assertFalse(self.grid.is_free((-1, 0)))
        self.assertFalse(self.grid.is_free((3, 1)))

    def test_to_strings_repr_and_eq(self) -> None:
        g1 = Grid.from_strings([".G", "@T"])
        g2 = Grid.from_strings(["..", "##"])
        self.assertEqual(g1.to_strings(), ["..", "##"])
        self.assertEqual(g1, g2)
        self.assertNotEqual(g1, Grid.from_strings(["..", ".#"]))
        self.assertNotEqual(g1, "not a grid")
        self.assertEqual(repr(g1), "Grid(width=2, height=2)")


class TestGridNeighbours(unittest.TestCase):
    def test_open_3x3_center_corner_edge(self) -> None:
        grid = Grid.from_strings(["...", "...", "..."])

        center = dict(grid.neighbours((1, 1)))
        self.assertEqual(len(center), 8)
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            self.assertEqual(center[(1 + dx, 1 + dy)], STRAIGHT_COST)
        for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            self.assertAlmostEqual(center[(1 + dx, 1 + dy)], math.sqrt(2.0))
            self.assertEqual(center[(1 + dx, 1 + dy)], DIAGONAL_COST)

        corner = dict(grid.neighbours((0, 0)))
        self.assertEqual(set(corner.keys()), {(1, 0), (0, 1), (1, 1)})

        edge = dict(grid.neighbours((1, 0)))
        self.assertEqual(
            set(edge.keys()),
            {(0, 0), (2, 0), (0, 1), (1, 1), (2, 1)},
        )

    def test_single_wall_blocks_corner_cutting(self) -> None:
        # Wall at (1, 0) blocks diagonal move from (0, 0) to (1, 1),
        # even though (0, 1) and (1, 1) are free.
        grid = Grid.from_strings([
            ".#.",
            "...",
            "...",
        ])
        from_top_left = dict(grid.neighbours((0, 0)))
        self.assertEqual(set(from_top_left.keys()), {(0, 1)})
        self.assertNotIn((1, 1), from_top_left)

        # Symmetrically, from (1, 1) we cannot cut past (1, 0) to (0, 0) or (2, 0).
        from_center = dict(grid.neighbours((1, 1)))
        self.assertNotIn((0, 0), from_center)
        self.assertNotIn((2, 0), from_center)
        self.assertIn((0, 2), from_center)
        self.assertIn((2, 2), from_center)

    def test_double_wall_diagonal_pinch_blocked(self) -> None:
        grid = Grid.from_strings([
            ".#",
            "#.",
        ])
        self.assertEqual(grid.neighbours((0, 0)), [])
        self.assertEqual(grid.neighbours((1, 1)), [])

    def test_wall_out_of_bounds_and_1x1(self) -> None:
        grid = Grid.from_strings([".#"])
        self.assertEqual(grid.neighbours((1, 0)), [])
        self.assertEqual(grid.neighbours((-1, 0)), [])
        self.assertEqual(grid.neighbours((2, 0)), [])

        single = Grid.from_strings(["."])
        self.assertEqual(single.neighbours((0, 0)), [])

    def test_neighbour_graph_symmetry(self) -> None:
        grid = Grid.from_strings([
            "..#..",
            ".#...",
            "...#.",
            ".#.#.",
        ])
        for y in range(grid.height):
            for x in range(grid.width):
                u = (x, y)
                for v, cost in grid.neighbours(u):
                    self.assertTrue(grid.is_free(v))
                    self.assertIn((u, cost), grid.neighbours(v))


if __name__ == "__main__":
    unittest.main()
