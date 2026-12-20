"""Unit tests for src/algorithms/hybrid_aco_astar.py."""

import math
import random
import unittest
from pathlib import Path

import numpy as np

from src.algorithms import astar
from src.algorithms.hybrid_aco_astar import distance_map
from src.core import Grid, octile
from src.core.movingai import load_map, load_scen

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def random_grid(rng: random.Random, width: int, height: int, wall_ratio: float) -> Grid:
    rows = ["".join("#" if rng.random() < wall_ratio else "." for _ in range(width)) for _ in range(height)]
    return Grid.from_strings(rows)


class TestDistanceMap(unittest.TestCase):
    def test_goal_is_zero_and_array_is_indexed_y_then_x(self) -> None:
        # Non-square grid (4 wide, 2 tall) so a swapped [x, y] index would fail.
        grid = Grid.from_strings(["....", "...."])
        dist = distance_map(grid, (3, 1))
        self.assertEqual(dist.shape, (2, 4))
        self.assertEqual(dist[1, 3], 0.0)

    def test_open_grid_equals_octile_distance(self) -> None:
        grid = Grid.from_strings(["......", "......", "......", "......"])
        goal = (2, 1)
        dist = distance_map(grid, goal)
        for y in range(grid.height):
            for x in range(grid.width):
                self.assertAlmostEqual(dist[y, x], octile((x, y), goal), places=9)

    def test_wall_forces_detour(self) -> None:
        grid = Grid.from_strings([".#.", ".#.", "..."])
        dist = distance_map(grid, (0, 0))
        # (2,0) -> down, down, left, left, up, up; both diagonal shortcuts squeeze a wall corner.
        self.assertAlmostEqual(dist[0, 2], 6.0)
        self.assertAlmostEqual(dist[2, 0], 2.0)

    def test_walls_and_sealed_off_cells_are_inf(self) -> None:
        grid = Grid.from_strings(["..#..", "..#..", "..#.."])
        dist = distance_map(grid, (0, 0))
        self.assertTrue(math.isinf(dist[1, 2]))  # the wall itself
        self.assertTrue(np.isinf(dist[:, 3:]).all())  # unreachable right-hand side
        self.assertTrue(np.isfinite(dist[:, :2]).all())  # reachable left-hand side

    def test_no_corner_cutting(self) -> None:
        # (1,1) touches (0,0) only diagonally between two walls: not a legal move.
        grid = Grid.from_strings([".#", "#."])
        dist = distance_map(grid, (0, 0))
        self.assertTrue(math.isinf(dist[1, 1]))

    def test_blocked_or_out_of_bounds_goal_gives_all_inf(self) -> None:
        grid = Grid.from_strings(["..", ".#"])
        self.assertTrue(np.isinf(distance_map(grid, (1, 1))).all())  # wall
        self.assertTrue(np.isinf(distance_map(grid, (-1, 0))).all())  # out of bounds


class TestDistanceMapAgainstAStar(unittest.TestCase):
    def test_matches_scenario_optimal_length_on_fixture(self) -> None:
        grid = load_map(FIXTURES / "tiny.map")
        for case in load_scen(FIXTURES / "tiny.map.scen"):
            dist = distance_map(grid, case.goal)
            self.assertAlmostEqual(dist[case.start[1], case.start[0]], case.optimal_length, places=6)

    def test_matches_astar_from_every_cell_on_random_grids(self) -> None:
        reachable = unreachable = 0
        for seed, wall_ratio in [(0, 0.2), (1, 0.3), (2, 0.4)]:
            with self.subTest(seed=seed, wall_ratio=wall_ratio):
                rng = random.Random(seed)
                grid = random_grid(rng, 14, 10, wall_ratio)
                free = [(x, y) for y in range(grid.height) for x in range(grid.width) if grid.is_free((x, y))]
                goal = rng.choice(free)
                dist = distance_map(grid, goal)
                for start in free:
                    result = astar.solve(grid, start, goal)
                    d = dist[start[1], start[0]]
                    if result.success:
                        reachable += 1
                        self.assertAlmostEqual(d, result.length, places=9, msg=f"start={start}")
                    else:
                        unreachable += 1
                        self.assertTrue(math.isinf(d), f"start={start}: A* found no path but distance is {d}")
        # Guard against a vacuous test: both outcomes must actually occur.
        self.assertGreater(reachable, 0)
        self.assertGreater(unreachable, 0)


@unittest.skip("Pending implementation of hybrid_aco_astar.solve")
class TestHybridACOAStar(unittest.TestCase):
    def test_placeholder(self) -> None:
        pass
