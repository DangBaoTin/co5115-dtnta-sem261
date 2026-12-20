"""Theta* figures for the report and video (Owner: P2).

Run from the repository root:

    python -m data.download_maps --set tuning --map 32room_000
    python -m experiments.p2_figures

Writes PDF and PNG figures to ``report/assets/p2/`` and animations to
``results/p2/``. Every figure is deterministic: no random choices.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image

from src.algorithms import astar, theta_star
from src.core import Grid, Result
from src.core.movingai import load_map
from src.viz.draw import animate_trace, draw_path

ROOT = Path(__file__).resolve().parents[1]

# Open 30x18 map with three blocks; S bottom-left, G top-right at a shallow angle,
# so the 8-connected A* path visibly zig-zags.
ZIGZAG_ROWS = [
    "..............................",
    "..............................",
    "..............................",
    "..........####................",
    "..........####................",
    "..........####................",
    "..............................",
    "..............................",
    "....................###.......",
    "....................###.......",
    "....................###.......",
    "..............................",
    ".....###......................",
    ".....###......................",
    "..............................",
    "..............................",
    "..............................",
    "..............................",
]
ZIGZAG_START, ZIGZAG_GOAL = (1, 16), (28, 1)

COUNTEREXAMPLE_ROWS = ["#...#", "..#..", ".#...", ".#..#"]
CE_START, CE_GOAL = (3, 2), (0, 1)
CE_OPTIMAL = [(3, 2), (3, 0), (2, 0), (0, 1)]

ROOMS_MAP = ROOT / "data" / "maps" / "tuning" / "32room_000.map"
ROOMS_START, ROOMS_GOAL = (20, 490), (490, 25)


def _save(fig_paths: list[Path], grid: Grid, results, **kwargs) -> None:
    for path in fig_paths:
        draw_path(grid, results, path, **kwargs)


def _side_by_side(left: Path, right: Path, output: Path) -> None:
    with Image.open(left) as a, Image.open(right) as b:
        height = max(a.height, b.height)
        canvas = Image.new("RGB", (a.width + b.width, height), "white")
        canvas.paste(a, (0, (height - a.height) // 2))
        canvas.paste(b, (a.width, (height - b.height) // 2))
        canvas.save(output)


def zigzag(out: Path) -> None:
    grid = Grid.from_strings(ZIGZAG_ROWS)
    a = astar.solve(grid, ZIGZAG_START, ZIGZAG_GOAL, record_trace=True)
    t = theta_star.solve(grid, ZIGZAG_START, ZIGZAG_GOAL, record_trace=True)
    for ext in ("pdf", "png"):
        draw_path(grid, a, out / f"zigzag_astar.{ext}", labels=[f"A* · length {a.length:.2f}"],
                  title=f"A* (8-connected): {len(a.path) - 1} steps")
        draw_path(grid, t, out / f"zigzag_theta.{ext}", labels=[f"Theta* · length {t.length:.2f}"],
                  title=f"Theta* (any-angle): {len(t.path) - 1} segments")
    _side_by_side(out / "zigzag_astar.png", out / "zigzag_theta.png", out / "zigzag_side_by_side.png")
    print(f"zigzag: A* {a.length:.3f} ({a.nodes_expanded} expanded), "
          f"Theta* {t.length:.3f} ({t.nodes_expanded} expanded)")


def counterexample(out: Path) -> None:
    grid = Grid.from_strings(COUNTEREXAMPLE_ROWS)
    a = astar.solve(grid, CE_START, CE_GOAL)
    t = theta_star.solve(grid, CE_START, CE_GOAL)
    optimal = Result(path=CE_OPTIMAL, success=True, length=3 + math.sqrt(5))
    labels = [f"A* {a.length:.3f}", f"Theta* {t.length:.3f}", f"Optimal any-angle {optimal.length:.3f}"]
    for ext in ("pdf", "png"):
        draw_path(grid, [a, t, optimal], out / f"counterexample.{ext}", labels=labels,
                  title="Basic Theta* is not optimal")
    print(f"counterexample: A* {a.length:.3f}, Theta* {t.length:.3f}, optimal {optimal.length:.3f}")


def rooms(out: Path, video: Path, make_video: bool = True) -> None:
    if not ROOMS_MAP.exists():
        print(f"skip rooms: {ROOMS_MAP} missing (python -m data.download_maps --set tuning --map 32room_000)")
        return
    grid = load_map(ROOMS_MAP)
    a = astar.solve(grid, ROOMS_START, ROOMS_GOAL, record_trace=True)
    t = theta_star.solve(grid, ROOMS_START, ROOMS_GOAL, record_trace=True)
    gap = 100 * (t.length - a.length) / a.length
    labels = [f"A* {a.length:.1f} · {a.nodes_expanded} expanded",
              f"Theta* {t.length:.1f} · {t.nodes_expanded} expanded"]
    for ext in ("pdf", "png"):
        draw_path(grid, [a, t], out / f"rooms_32room_000.{ext}", labels=labels,
                  title=f"32room_000 (512x512): Theta* {gap:+.1f}% vs A*", show_explored=False)
    if make_video:
        animate_trace(grid, a, video / "rooms_astar.mp4", fps=30, max_frames=150, title="A* on 32room_000")
        animate_trace(grid, t, video / "rooms_theta.mp4", fps=30, max_frames=150, title="Theta* on 32room_000")
    print(f"rooms: A* {a.length:.3f} ({a.nodes_expanded}), Theta* {t.length:.3f} "
          f"({t.nodes_expanded}), gap {gap:+.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "assets" / "p2")
    parser.add_argument("--video", type=Path, default=ROOT / "results" / "p2")
    parser.add_argument("--no-video", action="store_true", help="Skip the MP4 animations (needs ffmpeg)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.video.mkdir(parents=True, exist_ok=True)
    zigzag(args.out)
    counterexample(args.out)
    rooms(args.out, args.video, make_video=not args.no_video)


if __name__ == "__main__":
    main()
