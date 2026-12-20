"""Unit tests for src/algorithms/hybrid_aco_astar.py."""

import inspect
import math
import random
import unittest
from pathlib import Path

import numpy as np

from src.algorithms import aco, astar
from src.algorithms.hybrid_aco_astar import (
    DEFAULT_TAU_MAX,
    DEFAULT_TAU_MIN,
    AStarRepair,
    _grid_path_length,
    _remove_cycles,
    distance_map,
    seed_pheromone,
    shortcut_segment,
)
from src.core import Grid, octile
from src.core.movingai import load_map, load_scen
from src.core.result import Budget, Cell

FIXTURES = Path(__file__).resolve().parent / "fixtures"

# A 5 wide, 3 tall grid with no walls, and two paths on it from (0, 0) to (4, 0).
# The detour leaves row 0 and comes back, so its length is 2 + 3 * sqrt(2); the straight path has length 4.
OPEN_GRID = ["." * 5] * 3
DETOUR_PATH = [(0, 0), (0, 1), (1, 2), (2, 2), (3, 1), (4, 0)]
STRAIGHT_PATH = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------


def random_grid(rng: random.Random, width: int, height: int, wall_ratio: float) -> Grid:
    rows = ["".join("#" if rng.random() < wall_ratio else "." for _ in range(width)) for _ in range(height)]
    return Grid.from_strings(rows)


def free_cells(grid: Grid) -> list[Cell]:
    return [(x, y) for y in range(grid.height) for x in range(grid.width) if grid.is_free((x, y))]


def random_walk(rng: random.Random, grid: Grid, free: list[Cell]) -> list[Cell]:
    """A valid grid path that usually contains loops and detours."""
    walk = [rng.choice(free)]
    for _ in range(rng.randint(2, 40)):
        options = grid.neighbours(walk[-1])
        if not options:
            break
        walk.append(rng.choice(options)[0])
    return walk


def assert_valid_grid_path(testcase: unittest.TestCase, grid: Grid, path: list[Cell]) -> None:
    for a, b in zip(path, path[1:]):
        testcase.assertIn(b, dict(grid.neighbours(a)), f"illegal step {a} -> {b}")


# --------------------------------------------------------------------------------------------------
# distance_map
# --------------------------------------------------------------------------------------------------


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
                free = free_cells(grid)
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


# --------------------------------------------------------------------------------------------------
# _remove_cycles and shortcut_segment
# --------------------------------------------------------------------------------------------------


class TestRemoveCycles(unittest.TestCase):
    def test_cuts_loops_back_to_first_visit(self) -> None:
        self.assertEqual(_remove_cycles([1, 2, 3, 2, 4]), [1, 2, 4])
        self.assertEqual(_remove_cycles([1, 2, 1, 3]), [1, 3])
        self.assertEqual(_remove_cycles([1, 2, 3, 4, 3, 2, 5]), [1, 2, 5])

    def test_path_without_loops_is_unchanged(self) -> None:
        self.assertEqual(_remove_cycles([1, 2, 3]), [1, 2, 3])
        self.assertEqual(_remove_cycles([]), [])


class TestShortcutSegment(unittest.TestCase):
    def test_whole_detour_is_replaced_by_straight_line(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        path, expanded = shortcut_segment(grid, DETOUR_PATH, 0, 5)
        self.assertEqual(path, STRAIGHT_PATH)
        self.assertGreater(expanded, 0)

    def test_only_the_chosen_segment_changes(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        path, _ = shortcut_segment(grid, DETOUR_PATH, 1, 4)
        self.assertEqual(path, [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (4, 0)])
        assert_valid_grid_path(self, grid, path)
        self.assertLess(_grid_path_length(path), _grid_path_length(DETOUR_PATH))

    def test_optimal_path_is_returned_unchanged(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        path, expanded = shortcut_segment(grid, STRAIGHT_PATH, 0, 4)
        self.assertIs(path, STRAIGHT_PATH)
        self.assertGreater(expanded, 0)  # the A* work is still counted

    def test_walls_are_respected(self) -> None:
        # The only way from (1,0) to (3,0) goes around the wall; both diagonals would cut its corners.
        grid = Grid.from_strings(["..#..", "..#..", "....."])
        around = [(1, 0), (1, 1), (1, 2), (2, 2), (3, 2), (3, 1), (3, 0)]
        path, _ = shortcut_segment(grid, around, 0, 6)
        self.assertEqual(path, around)

    def test_invalid_indices_raise(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        for i, j in [(2, 2), (3, 1), (-1, 2), (0, 6)]:
            with self.assertRaises(ValueError):
                shortcut_segment(grid, DETOUR_PATH, i, j)

    def test_random_walks_stay_valid_and_never_get_longer(self) -> None:
        rng = random.Random(0)
        grid = random_grid(rng, 12, 12, 0.15)
        free = free_cells(grid)
        changed = 0
        for trial in range(200):
            walk = random_walk(rng, grid, free)
            if len(walk) < 2:
                continue
            i = rng.randrange(len(walk) - 1)
            j = rng.randrange(i + 1, len(walk))
            path, _ = shortcut_segment(grid, walk, i, j)
            with self.subTest(trial=trial):
                self.assertEqual((path[0], path[-1]), (walk[0], walk[-1]))
                assert_valid_grid_path(self, grid, path)
                self.assertLessEqual(_grid_path_length(path), _grid_path_length(walk) + 1e-9)
                if path is not walk:
                    changed += 1
                    self.assertEqual(len(set(path)), len(path), "improved path still contains a loop")
        self.assertGreater(changed, 0)  # guard against a vacuous test


# --------------------------------------------------------------------------------------------------
# AStarRepair
# --------------------------------------------------------------------------------------------------


class TestAStarRepair(unittest.TestCase):
    def test_repairs_a_detour(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        repair = AStarRepair(grid, seed=0, attempts=30, max_span=10)
        path = repair(DETOUR_PATH)
        self.assertEqual((path[0], path[-1]), (DETOUR_PATH[0], DETOUR_PATH[-1]))
        assert_valid_grid_path(self, grid, path)
        self.assertLess(_grid_path_length(path), _grid_path_length(DETOUR_PATH))

    def test_same_seed_gives_same_results(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        first = AStarRepair(grid, seed=7, attempts=4, max_span=10)
        second = AStarRepair(grid, seed=7, attempts=4, max_span=10)
        for _ in range(3):
            self.assertEqual(first(DETOUR_PATH), second(DETOUR_PATH))
        self.assertEqual(first.nodes_expanded, second.nodes_expanded)

    def test_work_accumulates_even_without_improvement(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        repair = AStarRepair(grid, seed=0, attempts=3)
        self.assertEqual(repair.nodes_expanded, 0)
        self.assertEqual(repair(STRAIGHT_PATH), STRAIGHT_PATH)
        after_first = repair.nodes_expanded
        self.assertGreater(after_first, 0)
        repair(STRAIGHT_PATH)
        self.assertGreater(repair.nodes_expanded, after_first)

    def test_paths_with_fewer_than_three_cells_are_untouched(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        repair = AStarRepair(grid)
        for path in ([], [(0, 0)], [(0, 0), (1, 0)]):
            self.assertEqual(repair(path), path)
        self.assertEqual(repair.nodes_expanded, 0)

    def test_invalid_parameters_raise(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        with self.assertRaises(ValueError):
            AStarRepair(grid, attempts=0)
        with self.assertRaises(ValueError):
            AStarRepair(grid, max_span=1)

    def test_random_walks_stay_valid_and_never_get_longer(self) -> None:
        rng = random.Random(1)
        grid = random_grid(rng, 12, 12, 0.15)
        free = free_cells(grid)
        repair = AStarRepair(grid, seed=1, attempts=3, max_span=8)
        improved = 0
        for trial in range(100):
            walk = random_walk(rng, grid, free)
            path = repair(walk)
            with self.subTest(trial=trial):
                self.assertEqual((path[0], path[-1]), (walk[0], walk[-1]))
                assert_valid_grid_path(self, grid, path)
                self.assertLessEqual(_grid_path_length(path), _grid_path_length(walk) + 1e-9)
                improved += path is not walk
        self.assertGreater(improved, 0)  # guard against a vacuous test


# --------------------------------------------------------------------------------------------------
# seed_pheromone
# --------------------------------------------------------------------------------------------------


class TestSeedPheromone(unittest.TestCase):
    # Direction indices follow aco.DELTA_TO_DIR: N=0, S=1, W=2, E=3, NW=4, NE=5, SW=6, SE=7.
    N, S, W, E, SE = 0, 1, 2, 3, 7

    def test_path_edges_are_raised_and_indexed_y_x_direction(self) -> None:
        # 4 wide, 3 tall: a swapped [x, y] index would be out of range or hit the wrong cell.
        grid = Grid.from_strings(["....", "....", "...."])
        tau = seed_pheromone(grid, [(0, 0), (1, 0), (1, 1), (2, 2)], tau_min=0.1, tau_max=2.0)
        self.assertEqual(tau.shape, (3, 4, 8))
        self.assertEqual(tau[0, 0, self.E], 2.0)  # (0,0) -> (1,0)
        self.assertEqual(tau[0, 1, self.S], 2.0)  # (1,0) -> (1,1)
        self.assertEqual(tau[1, 1, self.SE], 2.0)  # (1,1) -> (2,2)

    def test_only_the_walked_edges_differ_from_the_baseline(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        tau = seed_pheromone(grid, DETOUR_PATH)
        self.assertEqual(int((tau == DEFAULT_TAU_MAX).sum()), len(DETOUR_PATH) - 1)
        self.assertEqual(int((tau == DEFAULT_TAU_MIN).sum()), tau.size - (len(DETOUR_PATH) - 1))

    def test_edges_are_directed(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        tau = seed_pheromone(grid, [(0, 0), (1, 0)])
        self.assertEqual(tau[0, 0, self.E], DEFAULT_TAU_MAX)
        self.assertEqual(tau[0, 1, self.W], DEFAULT_TAU_MIN)  # the way back is not seeded

    def test_custom_baseline_and_bounds(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        tau = seed_pheromone(grid, STRAIGHT_PATH, tau_min=0.5, tau_max=4.0, baseline=1.5)
        self.assertEqual(float(tau.max()), 4.0)
        self.assertEqual(float(tau.min()), 1.5)

    def test_paths_without_edges_give_a_uniform_baseline(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        for path in ([], [(0, 0)]):
            tau = seed_pheromone(grid, path)
            self.assertTrue((tau == DEFAULT_TAU_MIN).all())

    def test_illegal_steps_raise(self) -> None:
        grid = Grid.from_strings(["..#", "#..", "..."])
        bad_paths = {
            "jump": [(0, 0), (2, 0)],
            "into a wall": [(1, 0), (2, 0)],
            "corner cut": [(0, 0), (1, 1)],  # the wall at (0,1) blocks this diagonal
            "repeat": [(0, 0), (0, 0)],
        }
        for name, path in bad_paths.items():
            with self.subTest(name), self.assertRaises(ValueError):
                seed_pheromone(grid, path)

    def test_invalid_levels_raise(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        for kwargs in (
            {"tau_min": 0.0},
            {"tau_min": 1.0, "tau_max": 1.0},
            {"tau_min": 2.0, "tau_max": 1.0},
            {"baseline": 0.001},  # below tau_min
            {"baseline": 1.5},  # above tau_max
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                seed_pheromone(grid, STRAIGHT_PATH, **kwargs)

    def test_default_bounds_match_aco_defaults(self) -> None:
        params = inspect.signature(aco.solve).parameters
        self.assertEqual(DEFAULT_TAU_MIN, params["tau_min"].default)
        self.assertEqual(DEFAULT_TAU_MAX, params["tau_max"].default)

    def test_aco_accepts_the_seed_and_returns_a_valid_path(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        tau = seed_pheromone(grid, STRAIGHT_PATH)
        result = aco.solve(grid, (0, 0), (4, 0), seed=0, budget=Budget(max_time=2.0), initial_pheromone=tau)
        self.assertTrue(result.success)
        assert_valid_grid_path(self, grid, result.path)


# --------------------------------------------------------------------------------------------------
# solve
# --------------------------------------------------------------------------------------------------


@unittest.skip("Pending implementation of hybrid_aco_astar.solve")
class TestHybridACOAStar(unittest.TestCase):
    def test_placeholder(self) -> None:
        pass
