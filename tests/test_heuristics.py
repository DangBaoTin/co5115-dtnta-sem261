"""Unit tests for src/core/heuristics.py (Owner: P1)."""

from __future__ import annotations

import math
import unittest

from src.core import HEURISTICS, Grid, euclidean, octile, zero


class TestHeuristicsValues(unittest.TestCase):
    def test_octile_values(self) -> None:
        val_same = octile((3, 4), (3, 4))
        self.assertIsInstance(val_same, float)
        self.assertEqual(val_same, 0.0)

        # Axis-aligned moves
        self.assertEqual(octile((0, 0), (5, 0)), 5.0)
        self.assertEqual(octile((0, 0), (0, 7)), 7.0)

        # Pure diagonal moves
        self.assertAlmostEqual(octile((0, 0), (4, 4)), 4.0 * math.sqrt(2.0))

        # Mixed move: dx=5, dy=2 -> 3 straight + 2 diagonal
        self.assertAlmostEqual(octile((1, 2), (6, 4)), 3.0 + 2.0 * math.sqrt(2.0))

        # Reversed / negative coordinates
        self.assertAlmostEqual(octile((6, 4), (1, 2)), 3.0 + 2.0 * math.sqrt(2.0))
        self.assertAlmostEqual(octile((-2, -3), (1, -1)), 1.0 + 2.0 * math.sqrt(2.0))

    def test_euclidean_values(self) -> None:
        val_same = euclidean((2, 5), (2, 5))
        self.assertIsInstance(val_same, float)
        self.assertEqual(val_same, 0.0)

        self.assertEqual(euclidean((0, 0), (4, 0)), 4.0)
        self.assertEqual(euclidean((1, 2), (4, 6)), 5.0)
        self.assertAlmostEqual(euclidean((0, 0), (1, 1)), math.sqrt(2.0))

    def test_zero_values(self) -> None:
        for a, b in [((0, 0), (0, 0)), ((1, 2), (10, 20)), ((-3, 5), (7, -1))]:
            val = zero(a, b)
            self.assertIsInstance(val, float)
            self.assertEqual(val, 0.0)

    def test_heuristics_registry(self) -> None:
        self.assertEqual(set(HEURISTICS.keys()), {"octile", "euclidean", "zero"})
        self.assertIs(HEURISTICS["octile"], octile)
        self.assertIs(HEURISTICS["euclidean"], euclidean)
        self.assertIs(HEURISTICS["zero"], zero)


class TestHeuristicsProperties(unittest.TestCase):
    PAIRS = [
        ((0, 0), (0, 0)),
        ((0, 0), (5, 0)),
        ((0, 0), (0, 4)),
        ((1, 1), (4, 4)),
        ((1, 2), (7, 5)),
        ((6, 8), (2, 1)),
    ]

    def test_non_negativity_identity_symmetry_and_dominance(self) -> None:
        for a, b in self.PAIRS:
            z = zero(a, b)
            e = euclidean(a, b)
            o = octile(a, b)
            self.assertGreaterEqual(z, 0.0)
            self.assertGreaterEqual(e, 0.0)
            self.assertGreaterEqual(o, 0.0)
            self.assertLessEqual(z, e + 1e-12)
            self.assertLessEqual(e, o + 1e-12)

            for h in (octile, euclidean, zero):
                self.assertEqual(h(a, a), 0.0)
                self.assertAlmostEqual(h(a, b), h(b, a))

    def test_consistency_triangle_inequality_on_grid(self) -> None:
        grid = Grid.from_strings([
            "..#..",
            ".#...",
            "...#.",
            ".#.#.",
        ])
        free_cells = [
            (x, y)
            for y in range(grid.height)
            for x in range(grid.width)
            if grid.is_free((x, y))
        ]
        for h in (octile, euclidean, zero):
            for u in free_cells:
                for v, cost in grid.neighbours(u):
                    for g in free_cells:
                        self.assertLessEqual(h(u, g), cost + h(v, g) + 1e-12)


if __name__ == "__main__":
    unittest.main()
