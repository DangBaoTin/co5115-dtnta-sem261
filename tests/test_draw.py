"""Unit tests for src/viz/draw.py (Owner: P2)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageSequence

from src.algorithms import astar, theta_star
from src.core import Grid, Result
from src.viz.draw import animate_trace, draw_path

ROWS = ["..........", "..####....", "..#.......", "..#..###..", ".........."]


def gif_stats(path: Path) -> tuple[int, int]:
    """Return (frame count, total duration in ms). Pillow merges identical frames."""
    with Image.open(path) as image:
        self_format = image.format
        durations = [frame.info.get("duration", 0) for frame in ImageSequence.Iterator(image)]
    assert self_format == "GIF"
    return len(durations), sum(durations)


class TestDraw(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = Grid.from_strings(ROWS)
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.a = astar.solve(self.grid, (0, 4), (9, 0), record_trace=True)
        self.t = theta_star.solve(self.grid, (0, 4), (9, 0), record_trace=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_draw_single_and_multiple_paths(self) -> None:
        single = self.out / "single.png"
        draw_path(self.grid, self.a, single, title="A*")
        both = self.out / "nested" / "both.png"
        draw_path(self.grid, [self.a, self.t], both, labels=["A*", "Theta*"])
        for path in (single, both):
            self.assertTrue(path.exists())
            with Image.open(path) as image:
                self.assertGreater(image.width, 100)

    def test_draw_returns_figure_without_output(self) -> None:
        import matplotlib.pyplot as plt

        fig = draw_path(self.grid, [self.a, self.t], show_explored=False)
        self.assertIsNotNone(fig)
        plt.close(fig)

    def test_draw_handles_failed_result_and_bad_labels(self) -> None:
        draw_path(self.grid, Result(), self.out / "empty.png")
        self.assertTrue((self.out / "empty.png").exists())
        with self.assertRaises(ValueError):
            draw_path(self.grid, [self.a, self.t], labels=["only one"])

    def test_animate_expansion_trace_gif(self) -> None:
        gif = self.out / "astar.gif"
        animate_trace(self.grid, self.a, gif, fps=10, max_frames=20, hold_frames=2)
        frames, duration = gif_stats(gif)
        drawn = min(20, len(self.a.trace))
        self.assertGreaterEqual(frames, drawn)
        self.assertAlmostEqual(duration, (drawn + 1 + 2) * 100, delta=50)

    def test_animate_path_per_frame_trace(self) -> None:
        paths = [self.a.path, self.t.path]
        result = Result(path=self.t.path, success=True, length=self.t.length, trace=paths)
        gif = self.out / "paths.gif"
        animate_trace(self.grid, result, gif, fps=5, hold_frames=1)
        frames, duration = gif_stats(gif)
        self.assertEqual(frames, 3)
        self.assertAlmostEqual(duration, 4 * 200, delta=50)

    def test_animate_rejects_missing_trace_and_format(self) -> None:
        with self.assertRaises(ValueError):
            animate_trace(self.grid, astar.solve(self.grid, (0, 4), (9, 0)), self.out / "x.gif")
        with self.assertRaises(ValueError):
            animate_trace(self.grid, self.a, self.out / "x.avi")


if __name__ == "__main__":
    unittest.main()
