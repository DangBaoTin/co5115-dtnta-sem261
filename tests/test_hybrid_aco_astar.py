"""Unit tests for src/algorithms/hybrid_aco_astar.py."""

import inspect
import itertools
import math
import random
import unittest
from pathlib import Path
from time import perf_counter
from unittest import mock

import numpy as np

from src.algorithms import aco, astar
from src.algorithms.hybrid_aco_astar import (
    DEFAULT_TAU_MAX,
    DEFAULT_TAU_MIN,
    AStarRepair,
    _grid_path_length,
    _polish_path,
    _remaining_budget,
    _remove_cycles,
    _run_aco_after_prep,
    distance_map,
    seed_pheromone,
    shortcut_segment,
)
from src.algorithms.hybrid_aco_astar import solve as hybrid_solve
from src.core import Grid, octile
from src.core.movingai import load_map, load_scen
from src.core.result import Budget, Cell, Result, get_algorithm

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


class TestRemainingBudget(unittest.TestCase):
    def test_time_limit_is_reduced_and_evaluations_are_kept(self) -> None:
        left = _remaining_budget(Budget(max_evals=100, max_time=2.0), 0.5)
        self.assertEqual(left, Budget(max_evals=100, max_time=1.5))

    def test_no_time_limit_is_left_unchanged(self) -> None:
        budget = Budget(max_evals=100, max_time=None)
        self.assertIs(_remaining_budget(budget, 99.0), budget)

    def test_used_up_time_gives_none(self) -> None:
        self.assertIsNone(_remaining_budget(Budget(max_time=1.0), 1.0))
        self.assertIsNone(_remaining_budget(Budget(max_time=1.0), 5.0))

    def test_missing_budget_means_the_default_budget(self) -> None:
        default = Budget()
        self.assertEqual(_remaining_budget(None, 1.0), Budget(max_evals=default.max_evals, max_time=default.max_time - 1.0))


class TestRunAcoAfterPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = Grid.from_strings(OPEN_GRID)
        self.start, self.goal = (0, 0), (4, 0)

    def run_after_prep(self, prep_seconds: float, budget: Budget, prep_nodes: int = 0, repair: AStarRepair | None = None, **aco_kwargs: object):
        # Pretend the preparation began prep_seconds ago.
        t0 = perf_counter() - prep_seconds
        return _run_aco_after_prep(self.grid, self.start, self.goal, 0, budget, t0, prep_nodes, repair, False, aco_kwargs)

    def test_history_and_runtime_include_the_preparation_time(self) -> None:
        result = self.run_after_prep(0.5, Budget(max_evals=60, max_time=30.0))
        self.assertTrue(result.success)
        self.assertGreaterEqual(result.runtime, 0.5)
        self.assertTrue(result.history)
        for time, _ in result.history:
            self.assertGreaterEqual(time, 0.5)
        self.assertAlmostEqual(result.history[-1][1], result.length)

    def test_evaluations_stay_those_of_the_ants(self) -> None:
        result = self.run_after_prep(0.0, Budget(max_evals=37, max_time=30.0), prep_nodes=11)
        self.assertEqual(result.evaluations, 37)

    def test_nodes_expanded_adds_preparation_and_repair_work(self) -> None:
        repair = AStarRepair(self.grid, seed=0)
        result = self.run_after_prep(0.0, Budget(max_evals=40, max_time=30.0), prep_nodes=11, repair=repair)
        self.assertGreater(repair.nodes_expanded, 0)  # ACO really called the repair
        self.assertEqual(result.nodes_expanded, 11 + repair.nodes_expanded)

    def test_without_repair_only_the_preparation_is_counted(self) -> None:
        result = self.run_after_prep(0.0, Budget(max_evals=40, max_time=30.0), prep_nodes=11)
        self.assertEqual(result.nodes_expanded, 11)

    def test_time_already_used_up_gives_a_failed_result(self) -> None:
        result = self.run_after_prep(10.0, Budget(max_evals=40, max_time=1.0), prep_nodes=11)
        self.assertFalse(result.success)
        self.assertEqual(result.path, [])
        self.assertEqual(result.stop_reason, "max_time")
        self.assertEqual((result.evaluations, result.nodes_expanded), (0, 11))
        self.assertGreaterEqual(result.runtime, 10.0)

    def test_total_time_stays_within_the_limit(self) -> None:
        # ACO would run for the full 0.4 s; with 0.3 s already spent it may only use about 0.1 s.
        start = perf_counter()
        result = self.run_after_prep(0.3, Budget(max_evals=None, max_time=0.4))
        self.assertLess(perf_counter() - start, 0.3)
        self.assertEqual(result.stop_reason, "max_time")

    def test_extra_aco_arguments_are_forwarded(self) -> None:
        tau = seed_pheromone(self.grid, STRAIGHT_PATH)
        result = self.run_after_prep(0.0, Budget(max_evals=9, max_time=30.0), num_ants=3, initial_pheromone=tau)
        self.assertEqual(result.evaluations, 9)

    def test_trace_is_returned_when_requested(self) -> None:
        t0 = perf_counter() - 10.0
        result = _run_aco_after_prep(self.grid, self.start, self.goal, 0, Budget(max_time=1.0), t0, 0, None, True, {})
        self.assertEqual(result.trace, [])  # requested, but ACO never ran


ALL_OFF = {"use_wall_aware_hint": False, "use_pheromone_seeding": False, "use_astar_repair": False}


class TestSolveDispatch(unittest.TestCase):
    """Cases that never involve the hybrid components: they must behave exactly like plain ACO."""

    def assert_same_as_aco(self, grid: Grid, start: Cell, goal: Cell, seed: int, **aco_kwargs: object) -> None:
        # An evaluation-only budget keeps both runs deterministic (no wall-clock cutoff).
        budget = Budget(max_evals=150, max_time=None)
        expected = aco.solve(grid, start, goal, seed, budget, **aco_kwargs)
        actual = hybrid_solve(grid, start, goal, seed, budget, **ALL_OFF, **aco_kwargs)
        self.assertEqual(actual.path, expected.path)
        self.assertEqual(actual.length, expected.length)
        self.assertEqual(actual.evaluations, expected.evaluations)
        self.assertEqual(actual.stop_reason, expected.stop_reason)

    def test_all_components_off_is_plain_aco(self) -> None:
        open_grid = Grid.from_strings(["." * 8] * 6)
        walled = Grid.from_strings(["........", "..####..", "..#.....", "..#.###.", "........", "........"])
        for name, grid in (("open", open_grid), ("walled", walled)):
            for seed in (0, 1):
                with self.subTest(grid=name, seed=seed):
                    self.assert_same_as_aco(grid, (0, 0), (7, 5), seed)

    def test_aco_parameters_are_forwarded(self) -> None:
        grid = Grid.from_strings(["." * 8] * 6)
        self.assert_same_as_aco(grid, (0, 0), (7, 5), 3, num_ants=3, beta=1.0, rho=0.3, deposit_strategy="global_best")
        result = hybrid_solve(grid, (0, 0), (7, 5), 0, Budget(max_evals=7, max_time=None), **ALL_OFF, num_ants=2)
        self.assertEqual(result.evaluations, 7)

    def test_invalid_aco_parameter_raises(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        with self.assertRaises(ValueError):
            hybrid_solve(grid, (0, 0), (4, 0), **ALL_OFF, rho=2.0)

    def test_trivial_endpoints_are_answered_by_aco_even_with_components_on(self) -> None:
        grid = Grid.from_strings(["..#", "...", "..."])
        same = hybrid_solve(grid, (1, 1), (1, 1))
        self.assertTrue(same.success)
        self.assertEqual((same.path, same.length), ([(1, 1)], 0.0))
        for start, goal in (((2, 0), (0, 0)), ((0, 0), (2, 0)), ((5, 5), (0, 0))):  # wall, wall, out of bounds
            with self.subTest(start=start, goal=goal):
                result = hybrid_solve(grid, start, goal)
                self.assertFalse(result.success)
                self.assertEqual(result.path, [])
                self.assertEqual(result.stop_reason, "no_solution")

    def test_trace_flag_is_forwarded(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        result = hybrid_solve(grid, (0, 0), (4, 0), 0, Budget(max_evals=40, max_time=None), **ALL_OFF, record_trace=True)
        self.assertTrue(result.trace)

    def test_invalid_seed_weight_raises(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        for weight in (0.5, 0.0, -1.0, math.inf, math.nan):
            with self.subTest(seed_weight=weight), self.assertRaises(ValueError):
                hybrid_solve(grid, (0, 0), (4, 0), seed_weight=weight)


class TestSolveWallAwareHint(unittest.TestCase):
    """Only the wall-aware hint is switched on."""

    ONLY_HINT = {"use_wall_aware_hint": True, "use_pheromone_seeding": False, "use_astar_repair": False}

    # A long wall splits the grid into two halves joined only by a gap in the top row.
    # From (0, 23) to (20, 23), straight-line distance points into the wall.
    WALL_TRAP = ["." * 21] + ["." * 10 + "#" + "." * 10] * 23
    TRAP_START, TRAP_GOAL = (0, 23), (20, 23)

    def test_ants_receive_the_exact_distance_map(self) -> None:
        grid = Grid.from_strings(["..#.", "..#.", "...."])
        with mock.patch("src.algorithms.hybrid_aco_astar.aco_solve", wraps=aco.solve) as spy:
            hybrid_solve(grid, (0, 0), (3, 0), 0, Budget(max_evals=20, max_time=None), **self.ONLY_HINT)
        hint = spy.call_args.kwargs["hint_fn"]
        np.testing.assert_array_equal(hint, distance_map(grid, (3, 0)))

    def test_nodes_expanded_counts_every_cell_that_reaches_the_goal(self) -> None:
        # The wall cuts off the left column (3 cells), so 8 of the 11 free cells can reach the goal.
        grid = Grid.from_strings([".#...", ".#...", ".#.#."])
        reachable = int(np.isfinite(distance_map(grid, (4, 0))).sum())
        result = hybrid_solve(grid, (2, 2), (4, 0), 0, Budget(max_evals=20, max_time=None), **self.ONLY_HINT)
        self.assertEqual(reachable, 8)
        self.assertEqual(result.nodes_expanded, reachable)

    def test_result_is_a_valid_path_and_the_budget_is_shared(self) -> None:
        grid = Grid.from_strings(self.WALL_TRAP)
        budget = Budget(max_evals=1000, max_time=None)
        result = hybrid_solve(grid, self.TRAP_START, self.TRAP_GOAL, 0, budget, **self.ONLY_HINT)
        self.assertTrue(result.success)
        self.assertEqual((result.path[0], result.path[-1]), (self.TRAP_START, self.TRAP_GOAL))
        assert_valid_grid_path(self, grid, result.path)
        self.assertEqual(result.evaluations, 1000)
        self.assertGreater(result.history[0][0], 0.0)  # includes the time spent on the distance map

    def test_hint_helps_where_straight_line_distance_misleads(self) -> None:
        grid = Grid.from_strings(self.WALL_TRAP)
        budget = Budget(max_evals=100, max_time=None)
        plain = hinted = 0
        for seed in range(10):
            plain += aco.solve(grid, self.TRAP_START, self.TRAP_GOAL, seed, budget).success
            hinted += hybrid_solve(grid, self.TRAP_START, self.TRAP_GOAL, seed, budget, **self.ONLY_HINT).success
        self.assertGreater(hinted, plain)

    def test_a_hint_given_by_the_caller_is_rejected(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        with self.assertRaises(ValueError):
            hybrid_solve(grid, (0, 0), (4, 0), **self.ONLY_HINT, hint_fn=lambda cell, goal: 0.0)

    def test_a_hint_given_by_the_caller_is_kept_when_the_component_is_off(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        flat = np.zeros((grid.height, grid.width))
        result = hybrid_solve(grid, (0, 0), (4, 0), 0, Budget(max_evals=30, max_time=None), **ALL_OFF, hint_fn=flat)
        self.assertEqual(result.evaluations, 30)

    def test_unreachable_goal_fails_cleanly(self) -> None:
        grid = Grid.from_strings([".#.", ".#.", ".#."])
        result = hybrid_solve(grid, (0, 0), (2, 2), 0, Budget(max_evals=30, max_time=None), **self.ONLY_HINT)
        self.assertFalse(result.success)
        self.assertEqual(result.path, [])
        self.assertEqual(result.nodes_expanded, 3)  # only the goal's own column is reachable from the goal


class TestSeedFallback(unittest.TestCase):
    """_run_aco_after_prep returns the shorter of the seed path and ACO's best. ACO is replaced by a canned result."""

    SEED_LENGTH = _grid_path_length(DETOUR_PATH)  # 2 + 3 * sqrt(2)

    def run_with_canned_aco(self, canned: Result, seed_path: list[Cell], prep_seconds: float = 0.0) -> Result:
        grid = Grid.from_strings(OPEN_GRID)
        t0 = perf_counter() - prep_seconds
        with mock.patch("src.algorithms.hybrid_aco_astar.aco_solve", return_value=canned):
            return _run_aco_after_prep(grid, (0, 0), (4, 0), 0, Budget(max_time=30.0), t0, 0, None, False, {}, seed_path)

    def test_seed_wins_when_aco_found_a_longer_path(self) -> None:
        canned = Result(path=[(0, 0), (4, 0)], success=True, length=9.0, history=[(0.1, 9.0)])
        result = self.run_with_canned_aco(canned, STRAIGHT_PATH)
        self.assertEqual((result.path, result.length, result.success), (STRAIGHT_PATH, 4.0, True))
        self.assertEqual([length for _, length in result.history], [4.0])

    def test_aco_wins_when_it_found_a_shorter_path(self) -> None:
        better = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
        canned = Result(path=better, success=True, length=4.0, history=[(0.1, 7.0), (0.2, 4.0)])
        result = self.run_with_canned_aco(canned, DETOUR_PATH, prep_seconds=0.5)
        self.assertEqual((result.path, result.length), (better, 4.0))
        # The seed comes first, ACO's 7.0 does not beat it, and ACO's 4.0 does.
        self.assertEqual([length for _, length in result.history], [self.SEED_LENGTH, 4.0])
        times = [time for time, _ in result.history]
        self.assertEqual(times, sorted(times))
        self.assertGreaterEqual(times[0], 0.5)

    def test_aco_path_is_kept_on_a_tie(self) -> None:
        from_aco = [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (4, 0)]
        seed_path = [(0, 0), (1, 1), (2, 1), (3, 1), (4, 1), (4, 0)]  # a different path of the same length
        self.assertAlmostEqual(_grid_path_length(from_aco), _grid_path_length(seed_path))
        canned = Result(path=from_aco, success=True, length=_grid_path_length(from_aco), history=[(0.1, _grid_path_length(from_aco))])
        result = self.run_with_canned_aco(canned, seed_path)
        self.assertEqual(result.path, from_aco)

    def test_seed_is_returned_when_aco_fails(self) -> None:
        canned = Result(path=[], success=False, length=math.inf, evaluations=5, stop_reason="max_evals")
        result = self.run_with_canned_aco(canned, STRAIGHT_PATH)
        self.assertTrue(result.success)
        self.assertEqual((result.path, result.length), (STRAIGHT_PATH, 4.0))
        self.assertEqual(result.evaluations, 5)  # ACO's own accounting is untouched

    def test_seed_is_returned_when_the_time_is_already_used_up(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        t0 = perf_counter() - 10.0
        result = _run_aco_after_prep(grid, (0, 0), (4, 0), 0, Budget(max_time=1.0), t0, 7, None, False, {}, STRAIGHT_PATH)
        self.assertTrue(result.success)
        self.assertEqual((result.path, result.length, result.nodes_expanded, result.evaluations), (STRAIGHT_PATH, 4.0, 7, 0))
        self.assertEqual(result.stop_reason, "max_time")
        self.assertEqual(len(result.history), 1)

    def test_the_seed_path_object_is_copied(self) -> None:
        canned = Result(path=[], success=False, length=math.inf)
        seed_path = list(STRAIGHT_PATH)
        result = self.run_with_canned_aco(canned, seed_path)
        seed_path.append((9, 9))
        self.assertEqual(result.path, STRAIGHT_PATH)


class TestSolvePheromoneSeeding(unittest.TestCase):
    """Only pheromone seeding is switched on."""

    ONLY_SEEDING = {"use_wall_aware_hint": False, "use_pheromone_seeding": True, "use_astar_repair": False}

    def test_aco_starts_from_the_weighted_astar_path(self) -> None:
        grid = Grid.from_strings(["." * 8, ".####...", "....#...", "..#.....", "........"])
        start, goal = (0, 0), (7, 4)
        seed_path = astar.solve(grid, start, goal, w=2.0).path
        with mock.patch("src.algorithms.hybrid_aco_astar.aco_solve", wraps=aco.solve) as spy:
            hybrid_solve(grid, start, goal, 0, Budget(max_evals=20, max_time=None), **self.ONLY_SEEDING)
        np.testing.assert_array_equal(spy.call_args.kwargs["initial_pheromone"], seed_pheromone(grid, seed_path))
        self.assertNotIn("hint_fn", spy.call_args.kwargs)

    def test_custom_pheromone_bounds_are_used_for_the_seed(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        with mock.patch("src.algorithms.hybrid_aco_astar.aco_solve", wraps=aco.solve) as spy:
            hybrid_solve(grid, (0, 0), (4, 0), 0, Budget(max_evals=10, max_time=None), **self.ONLY_SEEDING, tau_min=0.05, tau_max=2.0)
        tau = spy.call_args.kwargs["initial_pheromone"]
        self.assertEqual((float(tau.min()), float(tau.max())), (0.05, 2.0))

    def test_seed_baseline_sets_the_level_of_the_other_edges(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        with mock.patch("src.algorithms.hybrid_aco_astar.aco_solve", wraps=aco.solve) as spy:
            hybrid_solve(grid, (0, 0), (4, 0), 0, Budget(max_evals=10, max_time=None), **self.ONLY_SEEDING, seed_baseline=0.2)
        self.assertEqual(float(spy.call_args.kwargs["initial_pheromone"].min()), 0.2)

    def test_baseline_at_tau_max_means_aco_starts_unseeded(self) -> None:
        # No contrast: the tensor equals ACO's own default start, so the seed only serves as the fallback answer.
        grid = Grid.from_strings(["." * 8] * 6)
        with mock.patch("src.algorithms.hybrid_aco_astar.aco_solve", wraps=aco.solve) as spy:
            result = hybrid_solve(grid, (0, 0), (7, 5), 4, Budget(max_evals=30, max_time=None), **self.ONLY_SEEDING, seed_baseline=DEFAULT_TAU_MAX)
        tau = spy.call_args.kwargs["initial_pheromone"]
        np.testing.assert_array_equal(tau, np.full(tau.shape, DEFAULT_TAU_MAX))
        self.assertTrue(result.success)

    def test_invalid_seed_baseline_raises(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        for baseline in (0.0, 5.0):
            with self.subTest(baseline=baseline), self.assertRaises(ValueError):
                hybrid_solve(grid, (0, 0), (4, 0), **self.ONLY_SEEDING, seed_baseline=baseline)

    def test_result_is_between_optimal_and_seed_weight_times_optimal(self) -> None:
        rng = random.Random(5)
        grid = random_grid(rng, 16, 12, 0.25)
        free = free_cells(grid)
        weight = 1.5
        checked = 0
        for _ in range(25):
            start, goal = rng.sample(free, 2)
            optimal = astar.solve(grid, start, goal)
            if not optimal.success:
                continue
            result = hybrid_solve(grid, start, goal, 0, Budget(max_evals=30, max_time=None), **self.ONLY_SEEDING, seed_weight=weight)
            with self.subTest(start=start, goal=goal):
                self.assertTrue(result.success)
                assert_valid_grid_path(self, grid, result.path)
                self.assertGreaterEqual(result.length, optimal.length - 1e-9)
                self.assertLessEqual(result.length, weight * optimal.length + 1e-9)
            checked += 1
        self.assertGreater(checked, 5)  # guard against a vacuous test

    def test_result_is_never_worse_than_the_seed(self) -> None:
        grid = Grid.from_strings(["." * 12] * 8)
        start, goal = (0, 0), (11, 7)
        seed_length = astar.solve(grid, start, goal, w=3.0).length
        # A single ant walk gives ACO almost no chance to improve, yet the seed is still returned.
        result = hybrid_solve(grid, start, goal, 0, Budget(max_evals=1, max_time=None), **self.ONLY_SEEDING, seed_weight=3.0)
        self.assertTrue(result.success)
        self.assertLessEqual(result.length, seed_length + 1e-9)

    def test_seed_weight_one_returns_an_optimal_path(self) -> None:
        grid = Grid.from_strings(["........", ".#####..", "......#.", ".####.#.", "........"])
        start, goal = (0, 0), (7, 4)
        optimal = astar.solve(grid, start, goal)
        result = hybrid_solve(grid, start, goal, 0, Budget(max_evals=10, max_time=None), **self.ONLY_SEEDING, seed_weight=1.0)
        self.assertAlmostEqual(result.length, optimal.length, places=9)

    def test_nodes_expanded_includes_the_seed_search(self) -> None:
        grid = Grid.from_strings(["." * 10] * 6)
        start, goal = (0, 0), (9, 5)
        seed_search = astar.solve(grid, start, goal, w=2.0)
        result = hybrid_solve(grid, start, goal, 0, Budget(max_evals=10, max_time=None), **self.ONLY_SEEDING)
        self.assertGreater(seed_search.nodes_expanded, 0)
        self.assertEqual(result.nodes_expanded, seed_search.nodes_expanded)

    def test_history_starts_with_the_seed_and_only_improves(self) -> None:
        grid = Grid.from_strings(["." * 12] * 8)
        start, goal = (0, 0), (11, 7)
        seed_length = astar.solve(grid, start, goal, w=2.0).length
        result = hybrid_solve(grid, start, goal, 0, Budget(max_evals=100, max_time=None), **self.ONLY_SEEDING)
        lengths = [length for _, length in result.history]
        self.assertAlmostEqual(lengths[0], seed_length)
        self.assertEqual(lengths, sorted(lengths, reverse=True))
        self.assertEqual(len(set(lengths)), len(lengths))
        self.assertAlmostEqual(lengths[-1], result.length)

    def test_unreachable_goal_has_no_seed_and_fails(self) -> None:
        grid = Grid.from_strings([".#.", ".#.", ".#."])
        result = hybrid_solve(grid, (0, 0), (2, 2), 0, Budget(max_evals=20, max_time=None), **self.ONLY_SEEDING)
        self.assertFalse(result.success)
        self.assertEqual(result.path, [])
        self.assertGreater(result.nodes_expanded, 0)  # the failed seed search is still counted

    def test_a_pheromone_given_by_the_caller_is_rejected(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        tau = np.ones((grid.height, grid.width, 8))
        with self.assertRaises(ValueError):
            hybrid_solve(grid, (0, 0), (4, 0), **self.ONLY_SEEDING, initial_pheromone=tau)


class TestSolveAStarRepair(unittest.TestCase):
    """Only A* repair is switched on."""

    ONLY_REPAIR = {"use_wall_aware_hint": False, "use_pheromone_seeding": False, "use_astar_repair": True}

    def test_aco_receives_a_repair_built_from_the_given_settings(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        with mock.patch("src.algorithms.hybrid_aco_astar.aco_solve", wraps=aco.solve) as spy:
            hybrid_solve(grid, (0, 0), (4, 0), 0, Budget(max_evals=10, max_time=None), **self.ONLY_REPAIR, repair_attempts=5, repair_max_span=12)
        repair = spy.call_args.kwargs["local_search_fn"]
        self.assertIsInstance(repair, AStarRepair)
        self.assertIs(repair.grid, grid)
        self.assertEqual((repair.attempts, repair.max_span), (5, 12))
        self.assertNotIn("hint_fn", spy.call_args.kwargs)
        self.assertNotIn("initial_pheromone", spy.call_args.kwargs)

    def test_nodes_expanded_is_the_repair_work(self) -> None:
        grid = Grid.from_strings(["." * 10] * 6)
        with mock.patch("src.algorithms.hybrid_aco_astar.aco_solve", wraps=aco.solve) as spy:
            result = hybrid_solve(grid, (0, 0), (9, 5), 0, Budget(max_evals=40, max_time=None), **self.ONLY_REPAIR)
        repair = spy.call_args.kwargs["local_search_fn"]
        self.assertGreater(repair.nodes_expanded, 0)
        self.assertEqual(result.nodes_expanded, repair.nodes_expanded)

    def test_result_is_valid_and_the_budget_is_respected(self) -> None:
        grid = Grid.from_strings(["........", "..####..", "..#.....", "..#.###.", "........", "........"])
        result = hybrid_solve(grid, (0, 0), (7, 5), 0, Budget(max_evals=60, max_time=None), **self.ONLY_REPAIR)
        self.assertTrue(result.success)
        self.assertEqual((result.path[0], result.path[-1]), ((0, 0), (7, 5)))
        assert_valid_grid_path(self, grid, result.path)
        self.assertEqual(result.evaluations, 60)

    def test_same_seed_gives_the_same_result(self) -> None:
        grid = Grid.from_strings(["." * 10] * 8)
        budget = Budget(max_evals=40, max_time=None)
        first = hybrid_solve(grid, (0, 0), (9, 7), 3, budget, **self.ONLY_REPAIR)
        second = hybrid_solve(grid, (0, 0), (9, 7), 3, budget, **self.ONLY_REPAIR)
        self.assertEqual((first.path, first.nodes_expanded), (second.path, second.nodes_expanded))

    def test_repair_shortens_the_paths_ants_find(self) -> None:
        grid = Grid.from_strings(["." * 16] * 16)
        budget = Budget(max_evals=40, max_time=None)
        plain, repaired = [], []
        for seed in range(8):
            plain.append(hybrid_solve(grid, (0, 0), (15, 15), seed, budget, **{**self.ONLY_REPAIR, "use_astar_repair": False}).length)
            repaired.append(hybrid_solve(grid, (0, 0), (15, 15), seed, budget, **self.ONLY_REPAIR).length)
        self.assertLess(sum(repaired), sum(plain))

    def test_a_local_search_given_by_the_caller_is_rejected(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        with self.assertRaises(ValueError):
            hybrid_solve(grid, (0, 0), (4, 0), **self.ONLY_REPAIR, local_search_fn=lambda path: path)

    def test_invalid_repair_settings_raise(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        for kwargs in ({"repair_attempts": 0}, {"repair_max_span": 1}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                hybrid_solve(grid, (0, 0), (4, 0), **self.ONLY_REPAIR, **kwargs)


class TestSolveAllCombinations(unittest.TestCase):
    """All eight on/off settings of the three components, run on the same walled grids."""

    COMBINATIONS = [
        {"use_wall_aware_hint": hint, "use_pheromone_seeding": seeding, "use_astar_repair": repair}
        for hint, seeding, repair in itertools.product((False, True), repeat=3)
    ]
    SEED_WEIGHT = 2.0
    BUDGET = Budget(max_evals=40, max_time=None)

    def setUp(self) -> None:
        rng = random.Random(11)
        self.grid = random_grid(rng, 16, 12, 0.22)
        free = free_cells(self.grid)
        self.cases = []
        while len(self.cases) < 4:
            start, goal = rng.sample(free, 2)
            optimal = astar.solve(self.grid, start, goal)
            if optimal.success and optimal.length > 5:
                self.cases.append((start, goal, optimal.length))

    def test_every_combination_returns_a_valid_path_within_the_bounds(self) -> None:
        for flags in self.COMBINATIONS:
            for start, goal, optimal in self.cases:
                with self.subTest(**flags, start=start, goal=goal):
                    result = hybrid_solve(self.grid, start, goal, 0, self.BUDGET, **flags)
                    self.assertTrue(result.success)
                    self.assertEqual((result.path[0], result.path[-1]), (start, goal))
                    assert_valid_grid_path(self, self.grid, result.path)
                    self.assertAlmostEqual(result.length, _grid_path_length(result.path), places=9)
                    self.assertGreaterEqual(result.length, optimal - 1e-9)
                    if flags["use_pheromone_seeding"]:
                        self.assertLessEqual(result.length, self.SEED_WEIGHT * optimal + 1e-9)

    def test_the_budget_and_the_work_are_reported_consistently(self) -> None:
        start, goal, _ = self.cases[0]
        for flags in self.COMBINATIONS:
            with self.subTest(**flags):
                result = hybrid_solve(self.grid, start, goal, 0, self.BUDGET, **flags)
                self.assertEqual(result.evaluations, 40)
                if any(flags.values()):
                    self.assertGreater(result.nodes_expanded, 0)
                else:
                    self.assertEqual(result.nodes_expanded, 0)  # plain ACO expands no A* nodes

    def test_history_is_a_valid_anytime_curve(self) -> None:
        start, goal, _ = self.cases[0]
        for flags in self.COMBINATIONS:
            with self.subTest(**flags):
                result = hybrid_solve(self.grid, start, goal, 0, self.BUDGET, **flags)
                times = [time for time, _ in result.history]
                lengths = [length for _, length in result.history]
                self.assertTrue(lengths)
                self.assertEqual(times, sorted(times))
                self.assertEqual(lengths, sorted(set(lengths), reverse=True))
                self.assertAlmostEqual(lengths[-1], result.length, places=9)
                self.assertLessEqual(times[-1], result.runtime)

    def test_same_seed_gives_the_same_result_for_every_combination(self) -> None:
        start, goal, _ = self.cases[1]
        for flags in self.COMBINATIONS:
            with self.subTest(**flags):
                first = hybrid_solve(self.grid, start, goal, 5, self.BUDGET, **flags)
                second = hybrid_solve(self.grid, start, goal, 5, self.BUDGET, **flags)
                self.assertEqual((first.path, first.nodes_expanded), (second.path, second.nodes_expanded))

    def test_the_default_call_has_every_component_on(self) -> None:
        start, goal, _ = self.cases[2]
        everything = {"use_wall_aware_hint": True, "use_pheromone_seeding": True, "use_astar_repair": True}
        default = hybrid_solve(self.grid, start, goal, 2, self.BUDGET)
        explicit = hybrid_solve(self.grid, start, goal, 2, self.BUDGET, **everything)
        self.assertEqual((default.path, default.nodes_expanded), (explicit.path, explicit.nodes_expanded))

    def test_it_is_registered_for_the_experiment_runner(self) -> None:
        self.assertIs(get_algorithm("hybrid_aco_astar"), hybrid_solve)

    def test_time_budget_is_respected_with_everything_on(self) -> None:
        start, goal, _ = self.cases[0]
        began = perf_counter()
        result = hybrid_solve(self.grid, start, goal, 0, Budget(max_evals=None, max_time=0.3))
        self.assertLess(perf_counter() - began, 0.3 + 0.2)
        self.assertTrue(result.success)


class TestPolishPath(unittest.TestCase):
    def test_kinks_are_removed_and_the_path_stays_valid(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        repair = AStarRepair(grid, seed=0, attempts=3, max_span=10)
        path = _polish_path(DETOUR_PATH, repair, 20, None)
        self.assertEqual((path[0], path[-1]), (DETOUR_PATH[0], DETOUR_PATH[-1]))
        assert_valid_grid_path(self, grid, path)
        self.assertLess(_grid_path_length(path), _grid_path_length(DETOUR_PATH))

    def test_zero_rounds_or_a_passed_deadline_do_nothing(self) -> None:
        grid = Grid.from_strings(OPEN_GRID)
        repair = AStarRepair(grid, seed=0)
        self.assertIs(_polish_path(DETOUR_PATH, repair, 0, None), DETOUR_PATH)
        self.assertIs(_polish_path(DETOUR_PATH, repair, 50, perf_counter() - 1.0), DETOUR_PATH)
        self.assertEqual(repair.nodes_expanded, 0)

    def test_more_rounds_never_make_the_path_longer(self) -> None:
        rng = random.Random(2)
        grid = random_grid(rng, 14, 14, 0.2)
        free = free_cells(grid)
        for trial in range(30):
            walk = random_walk(rng, grid, free)
            before = _grid_path_length(walk)
            path = _polish_path(walk, AStarRepair(grid, seed=trial, max_span=8), 10, None)
            with self.subTest(trial=trial):
                self.assertLessEqual(_grid_path_length(path), before + 1e-9)
                assert_valid_grid_path(self, grid, path)


class TestSolveSeedPolishing(unittest.TestCase):
    """The seed path is polished with the repair before it becomes the starting pheromone."""

    SEEDING_AND_REPAIR = {"use_wall_aware_hint": False, "use_pheromone_seeding": True, "use_astar_repair": True}
    SEED_WEIGHT = 6.0

    def setUp(self) -> None:
        # Find a start and goal where the greedy seed (large weight) has detours that polishing can remove.
        rng = random.Random(4)
        self.grid = random_grid(rng, 16, 16, 0.25)
        free = free_cells(self.grid)
        for _ in range(200):
            self.start, self.goal = rng.sample(free, 2)
            raw = astar.solve(self.grid, self.start, self.goal, w=self.SEED_WEIGHT)
            if raw.success and _grid_path_length(_polish_path(raw.path, AStarRepair(self.grid, seed=3), 100, None)) < raw.length - 1e-9:
                return
        self.fail("no start and goal with an improvable seed path")

    def pheromone_given_to_aco(self, **kwargs: object) -> np.ndarray:
        with mock.patch("src.algorithms.hybrid_aco_astar.aco_solve", wraps=aco.solve) as spy:
            hybrid_solve(self.grid, self.start, self.goal, 3, Budget(max_evals=5, max_time=None), seed_weight=self.SEED_WEIGHT, **kwargs)
        return spy.call_args.kwargs["initial_pheromone"]

    def test_pheromone_follows_the_polished_seed(self) -> None:
        raw = astar.solve(self.grid, self.start, self.goal, w=self.SEED_WEIGHT).path
        polished = _polish_path(raw, AStarRepair(self.grid, seed=3), 100, None)
        self.assertLess(_grid_path_length(polished), _grid_path_length(raw))
        tau = self.pheromone_given_to_aco(**self.SEEDING_AND_REPAIR, repair_max_span=30)
        np.testing.assert_array_equal(tau, seed_pheromone(self.grid, polished))

    def test_zero_polish_rounds_keep_the_raw_seed(self) -> None:
        raw = astar.solve(self.grid, self.start, self.goal, w=self.SEED_WEIGHT).path
        tau = self.pheromone_given_to_aco(**self.SEEDING_AND_REPAIR, polish_rounds=0)
        np.testing.assert_array_equal(tau, seed_pheromone(self.grid, raw))

    def test_without_repair_the_seed_is_not_polished(self) -> None:
        raw = astar.solve(self.grid, self.start, self.goal, w=self.SEED_WEIGHT).path
        tau = self.pheromone_given_to_aco(**{**self.SEEDING_AND_REPAIR, "use_astar_repair": False})
        np.testing.assert_array_equal(tau, seed_pheromone(self.grid, raw))

    def test_polishing_work_is_counted_and_the_result_is_no_longer_than_the_polished_seed(self) -> None:
        raw = astar.solve(self.grid, self.start, self.goal, w=self.SEED_WEIGHT)
        polished = _polish_path(raw.path, AStarRepair(self.grid, seed=3), 100, None)
        result = hybrid_solve(self.grid, self.start, self.goal, 3, Budget(max_evals=5, max_time=None), seed_weight=self.SEED_WEIGHT, repair_max_span=30, **self.SEEDING_AND_REPAIR)
        self.assertGreater(result.nodes_expanded, raw.nodes_expanded)
        self.assertLessEqual(result.length, _grid_path_length(polished) + 1e-9)

    def test_negative_polish_rounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            hybrid_solve(self.grid, self.start, self.goal, **self.SEEDING_AND_REPAIR, polish_rounds=-1)

    def test_polished_seed_is_returned_when_time_is_already_used_up(self) -> None:
        # The repair's work during preparation must still show up when ACO never starts.
        grid = Grid.from_strings(OPEN_GRID)
        repair = AStarRepair(grid, seed=0)
        repair.nodes_expanded = 5
        result = _run_aco_after_prep(grid, (0, 0), (4, 0), 0, Budget(max_time=1.0), perf_counter() - 10.0, 7, repair, False, {}, STRAIGHT_PATH)
        self.assertEqual(result.nodes_expanded, 12)
