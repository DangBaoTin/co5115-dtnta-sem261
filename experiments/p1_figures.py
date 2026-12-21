"""A* and JPS figures and trace animations for the report and video (Owner: P1).

Run from the repository root:

    python -m data.download_maps --set tiny --map arena
    python -m data.download_maps --set tuning --map 32room_000 --map random512-20-0
    python -m experiments.p1_figures

Writes PDF and PNG figures to ``report/assets/p1/`` and animations to
``results/p1/``. Defaults to ``.gif`` (uses Pillow, no ffmpeg required); pass
``--format mp4`` if ffmpeg is available on PATH. Every figure is deterministic.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from src.algorithms import astar, jps
from src.core import Grid, euclidean, octile, zero
from src.core.movingai import load_map, load_scen
from src.viz.draw import animate_trace, draw_path

ROOT = Path(__file__).resolve().parents[1]

# 11x7 grid illustrating both a double-wall diagonal pinch (x=3..4) and a
# single-wall corner (x=7) where diagonal corner-cutting is forbidden.
CORNER_CUTTING_ROWS = [
    "...........",
    "...#.......",
    "....#..#...",
    "...#...#...",
    ".......#...",
    "...........",
    "...........",
]
CC_START, CC_GOAL = (1, 2), (9, 2)


def _build_ablation_grid() -> Grid:
    """Build a 28x18 grid with a rightward decoy corridor for heuristic & weight ablation.

    The optimal path goes over the top of the barrier (shorter), while a greedy
    weighted search (w=2.0) commits into the decoy corridor toward the goal and
    exits through the lower-right gap for a slightly longer but bounded path.
    """
    width, height = 28, 18
    rows = [["." for _ in range(width)] for _ in range(height)]

    # Upper barrier blocking direct rightward diagonal bypass
    for x in range(6, 21):
        rows[7][x] = "#"
    # Right back wall of the decoy pocket (leave bottom gap at y=14..17)
    for y in range(7, 14):
        rows[y][20] = "#"
    # Floor of the decoy corridor (leave exit opening at x=19)
    for x in range(6, 19):
        rows[12][x] = "#"

    return Grid.from_strings(["".join(row) for row in rows])


ABLATION_START, ABLATION_GOAL = (2, 9), (25, 9)

ARENA_MAP = ROOT / "data" / "maps" / "tiny" / "arena.map"
ROOMS_MAP = ROOT / "data" / "maps" / "tuning" / "32room_000.map"
ROOMS_START, ROOMS_GOAL = (20, 490), (490, 25)
RANDOM_MAP = ROOT / "data" / "maps" / "tuning" / "random512-20-0.map"


def _save_both(out: Path, stem: str, grid: Grid, results, **kwargs) -> tuple[Path, Path]:
    pdf_path = out / f"{stem}.pdf"
    png_path = out / f"{stem}.png"
    draw_path(grid, results, pdf_path, **kwargs)
    draw_path(grid, results, png_path, **kwargs)
    return pdf_path, png_path


def _horizontal_panel(paths: Sequence[Path], output: Path, pad: int = 12) -> None:
    """Stitch two or more PNG figures horizontally onto a white canvas."""
    opened = [Image.open(path) for path in paths]
    try:
        total_width = sum(img.width for img in opened) + pad * max(0, len(opened) - 1)
        max_height = max(img.height for img in opened)
        canvas = Image.new("RGB", (total_width, max_height), "white")
        cursor_x = 0
        for img in opened:
            y_offset = (max_height - img.height) // 2
            canvas.paste(img, (cursor_x, y_offset))
            cursor_x += img.width + pad
        output.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output)
    finally:
        for img in opened:
            img.close()


def corner_cutting(out: Path) -> None:
    grid = Grid.from_strings(CORNER_CUTTING_ROWS)
    res = astar.solve(grid, CC_START, CC_GOAL, record_trace=True)
    _save_both(
        out,
        "corner_cutting",
        grid,
        res,
        labels=[f"A* (no corner cutting) · length {res.length:.3f}"],
        title="MovingAI 8-connected rule: no diagonal corner cutting",
        show_explored=False,
    )
    print(f"corner_cutting: length {res.length:.3f}, steps {len(res.path) - 1}, expanded {res.nodes_expanded}")


def heuristic_ablation(out: Path, video: Path, ext: str, make_video: bool) -> None:
    grid = _build_ablation_grid()
    start, goal = ABLATION_START, ABLATION_GOAL

    r_zero = astar.solve(grid, start, goal, heuristic=zero, record_trace=True)
    r_euc = astar.solve(grid, start, goal, heuristic=euclidean, record_trace=True)
    r_oct = astar.solve(grid, start, goal, heuristic=octile, record_trace=True)
    r_w15 = astar.solve(grid, start, goal, w=1.5, heuristic=octile, record_trace=True)
    r_w20 = astar.solve(grid, start, goal, w=2.0, heuristic=octile, record_trace=True)
    r_jps = jps.solve(grid, start, goal, record_trace=True)

    items = [
        ("ablation_dijkstra", r_zero, f"Dijkstra (h=0): {r_zero.nodes_expanded} expanded"),
        ("ablation_euclidean", r_euc, f"A* (Euclidean): {r_euc.nodes_expanded} expanded"),
        ("ablation_octile", r_oct, f"A* (Octile, w=1): {r_oct.nodes_expanded} expanded"),
        ("ablation_weighted_1_5", r_w15, f"Weighted A* (w=1.5): {r_w15.nodes_expanded} expanded"),
        ("ablation_weighted_2_0", r_w20, f"Weighted A* (w=2.0): {r_w20.nodes_expanded} expanded"),
        ("astar_vs_jps_synthetic_astar", r_oct, f"A* (Octile): {r_oct.nodes_expanded} expanded"),
        ("astar_vs_jps_synthetic_jps", r_jps, f"JPS: {r_jps.nodes_expanded} jump points"),
    ]
    for stem, res, title in items:
        _save_both(
            out,
            stem,
            grid,
            res,
            labels=[f"length {res.length:.3f} · {res.nodes_expanded} expanded"],
            title=title,
            show_explored=True,
        )

    _save_both(
        out,
        "ablation_paths_overlay",
        grid,
        [r_oct, r_w15, r_w20],
        labels=[
            f"w=1.0 · len {r_oct.length:.2f} ({r_oct.nodes_expanded} exp)",
            f"w=1.5 · len {r_w15.length:.2f} ({r_w15.nodes_expanded} exp)",
            f"w=2.0 · len {r_w20.length:.2f} ({r_w20.nodes_expanded} exp)",
        ],
        title="A* vs Weighted A* paths (decoy corridor)",
        show_explored=False,
    )

    _horizontal_panel(
        [out / "ablation_dijkstra.png", out / "ablation_euclidean.png", out / "ablation_octile.png"],
        out / "ablation_heuristics_panel.png",
    )
    _horizontal_panel(
        [out / "ablation_octile.png", out / "ablation_weighted_1_5.png", out / "ablation_weighted_2_0.png"],
        out / "ablation_weights_panel.png",
    )
    _horizontal_panel(
        [out / "astar_vs_jps_synthetic_astar.png", out / "astar_vs_jps_synthetic_jps.png"],
        out / "astar_vs_jps_synthetic_panel.png",
    )

    if make_video:
        animate_trace(grid, r_zero, video / f"ablation_dijkstra.{ext}", fps=20, max_frames=100,
                      title="Dijkstra (h=0) on decoy corridor")
        animate_trace(grid, r_oct, video / f"ablation_octile.{ext}", fps=20, max_frames=100,
                      title="A* (Octile) on decoy corridor")
        animate_trace(grid, r_w20, video / f"ablation_weighted_2_0.{ext}", fps=20, max_frames=100,
                      title="Weighted A* (w=2.0) on decoy corridor")
        animate_trace(grid, r_jps, video / f"ablation_jps.{ext}", fps=12, max_frames=100,
                      title="JPS on decoy corridor")

    print(
        f"ablation (synthetic 28x18): "
        f"zero={r_zero.length:.3f} ({r_zero.nodes_expanded}), "
        f"euc={r_euc.length:.3f} ({r_euc.nodes_expanded}), "
        f"oct={r_oct.length:.3f} ({r_oct.nodes_expanded}), "
        f"w1.5={r_w15.length:.3f} ({r_w15.nodes_expanded}), "
        f"w2.0={r_w20.length:.3f} ({r_w20.nodes_expanded}), "
        f"jps={r_jps.length:.3f} ({r_jps.nodes_expanded})"
    )


def arena(out: Path, video: Path, ext: str, make_video: bool) -> None:
    if not ARENA_MAP.exists():
        print(f"skip arena: {ARENA_MAP} missing (python -m data.download_maps --set tiny --map arena)")
        return
    scen_path = ARENA_MAP.with_suffix(".map.scen")
    grid = load_map(ARENA_MAP)
    scenarios = load_scen(scen_path)
    case = scenarios[int(0.8 * (len(scenarios) - 1))]
    start, goal = case.start, case.goal

    r_zero = astar.solve(grid, start, goal, heuristic=zero, record_trace=True)
    r_oct = astar.solve(grid, start, goal, heuristic=octile, record_trace=True)
    r_w20 = astar.solve(grid, start, goal, w=2.0, heuristic=octile, record_trace=True)
    r_jps = jps.solve(grid, start, goal, record_trace=True)

    assert math.isclose(r_oct.length, case.optimal_length, abs_tol=1e-6, rel_tol=1e-9), (
        f"arena case {case.case_id}: expected {case.optimal_length}, got {r_oct.length}"
    )

    items = [
        ("arena_dijkstra", r_zero, f"arena · Dijkstra (h=0): {r_zero.nodes_expanded} expanded"),
        ("arena_astar", r_oct, f"arena · A* (Octile): {r_oct.nodes_expanded} expanded"),
        ("arena_weighted_2_0", r_w20, f"arena · Weighted A* (w=2.0): {r_w20.nodes_expanded} expanded"),
        ("arena_jps", r_jps, f"arena · JPS: {r_jps.nodes_expanded} jump points"),
    ]
    for stem, res, title in items:
        _save_both(
            out,
            stem,
            grid,
            res,
            labels=[f"length {res.length:.2f} · {res.nodes_expanded} expanded"],
            title=title,
            show_explored=True,
        )

    _horizontal_panel(
        [out / "arena_dijkstra.png", out / "arena_astar.png", out / "arena_weighted_2_0.png"],
        out / "arena_ablation_panel.png",
    )
    _horizontal_panel(
        [out / "arena_astar.png", out / "arena_jps.png"],
        out / "arena_astar_vs_jps_panel.png",
    )

    if make_video:
        animate_trace(grid, r_zero, video / f"arena_dijkstra.{ext}", fps=20, max_frames=100,
                      hold_frames=20, title="Dijkstra (h=0) on arena (49x49)")
        animate_trace(grid, r_oct, video / f"arena_astar.{ext}", fps=20, max_frames=100,
                      hold_frames=20, title="A* (Octile) on arena (49x49)")
        animate_trace(grid, r_w20, video / f"arena_weighted_2_0.{ext}", fps=20, max_frames=100,
                      hold_frames=20, title="Weighted A* (w=2.0) on arena (49x49)")
        animate_trace(grid, r_jps, video / f"arena_jps.{ext}", fps=20, max_frames=100,
                      hold_frames=20, title="JPS on arena (49x49)")

    print(
        f"arena (case {case.case_id}, opt={case.optimal_length:.3f}): "
        f"zero={r_zero.length:.3f} ({r_zero.nodes_expanded}), "
        f"oct={r_oct.length:.3f} ({r_oct.nodes_expanded}), "
        f"w2.0={r_w20.length:.3f} ({r_w20.nodes_expanded}), "
        f"jps={r_jps.length:.3f} ({r_jps.nodes_expanded})"
    )


def rooms(out: Path, video: Path, ext: str, make_video: bool) -> None:
    if not ROOMS_MAP.exists():
        print(f"skip rooms: {ROOMS_MAP} missing (python -m data.download_maps --set tuning --map 32room_000)")
        return
    grid = load_map(ROOMS_MAP)
    start, goal = ROOMS_START, ROOMS_GOAL

    r_zero = astar.solve(grid, start, goal, heuristic=zero, record_trace=True)
    r_oct = astar.solve(grid, start, goal, heuristic=octile, record_trace=True)
    r_w15 = astar.solve(grid, start, goal, w=1.5, heuristic=octile, record_trace=True)
    r_w20 = astar.solve(grid, start, goal, w=2.0, heuristic=octile, record_trace=True)
    r_jps = jps.solve(grid, start, goal, record_trace=True)

    items = [
        ("rooms_32room_000_dijkstra", r_zero, f"32room_000 · Dijkstra (h=0): {r_zero.nodes_expanded} expanded"),
        ("rooms_32room_000_astar", r_oct, f"32room_000 · A* (Octile): {r_oct.nodes_expanded} expanded"),
        ("rooms_32room_000_weighted_2_0", r_w20, f"32room_000 · Weighted A* (w=2.0): {r_w20.nodes_expanded} expanded"),
        ("rooms_32room_000_jps", r_jps, f"32room_000 · JPS: {r_jps.nodes_expanded} jump points"),
    ]
    for stem, res, title in items:
        _save_both(
            out,
            stem,
            grid,
            res,
            labels=[f"length {res.length:.1f} · {res.nodes_expanded} expanded"],
            title=title,
            show_explored=True,
        )

    _save_both(
        out,
        "rooms_32room_000_paths",
        grid,
        [r_oct, r_w15, r_w20],
        labels=[
            f"A* w=1.0 · len {r_oct.length:.1f} ({r_oct.nodes_expanded} exp)",
            f"w=1.5 · len {r_w15.length:.1f} ({r_w15.nodes_expanded} exp)",
            f"w=2.0 · len {r_w20.length:.1f} ({r_w20.nodes_expanded} exp)",
        ],
        title="32room_000 (512x512): A* vs Weighted A*",
        show_explored=False,
    )

    _horizontal_panel(
        [
            out / "rooms_32room_000_dijkstra.png",
            out / "rooms_32room_000_astar.png",
            out / "rooms_32room_000_weighted_2_0.png",
        ],
        out / "rooms_32room_000_ablation_panel.png",
    )
    _horizontal_panel(
        [out / "rooms_32room_000_astar.png", out / "rooms_32room_000_jps.png"],
        out / "rooms_32room_000_astar_vs_jps_panel.png",
    )

    if make_video:
        animate_trace(grid, r_zero, video / f"rooms_32room_000_dijkstra.{ext}", fps=20, max_frames=90,
                      hold_frames=20, title="Dijkstra (h=0) on 32room_000")
        animate_trace(grid, r_oct, video / f"rooms_32room_000_astar.{ext}", fps=20, max_frames=90,
                      hold_frames=20, title="A* (Octile) on 32room_000")
        animate_trace(grid, r_w20, video / f"rooms_32room_000_weighted_2_0.{ext}", fps=20, max_frames=90,
                      hold_frames=20, title="Weighted A* (w=2.0) on 32room_000")
        animate_trace(grid, r_jps, video / f"rooms_32room_000_jps.{ext}", fps=20, max_frames=90,
                      hold_frames=20, title="JPS on 32room_000")

    print(
        f"rooms (32room_000): "
        f"zero={r_zero.length:.3f} ({r_zero.nodes_expanded}), "
        f"oct={r_oct.length:.3f} ({r_oct.nodes_expanded}), "
        f"w1.5={r_w15.length:.3f} ({r_w15.nodes_expanded}), "
        f"w2.0={r_w20.length:.3f} ({r_w20.nodes_expanded}), "
        f"jps={r_jps.length:.3f} ({r_jps.nodes_expanded})"
    )


def random_map(out: Path, video: Path, ext: str, make_video: bool) -> None:
    if not RANDOM_MAP.exists():
        print(f"skip random: {RANDOM_MAP} missing (python -m data.download_maps --set tuning --map random512-20-0)")
        return
    scen_path = RANDOM_MAP.with_suffix(".map.scen")
    grid = load_map(RANDOM_MAP)
    scenarios = load_scen(scen_path)
    case = scenarios[1000] if len(scenarios) > 1000 else scenarios[-1]
    start, goal = case.start, case.goal

    r_zero = astar.solve(grid, start, goal, heuristic=zero, record_trace=True)
    r_oct = astar.solve(grid, start, goal, heuristic=octile, record_trace=True)
    r_w20 = astar.solve(grid, start, goal, w=2.0, heuristic=octile, record_trace=True)

    assert math.isclose(r_oct.length, case.optimal_length, abs_tol=1e-6, rel_tol=1e-9), (
        f"random512-20-0 case {case.case_id}: expected {case.optimal_length}, got {r_oct.length}"
    )

    items = [
        ("random_20_dijkstra", r_zero, f"random512-20-0 · Dijkstra (h=0): {r_zero.nodes_expanded} expanded"),
        ("random_20_astar", r_oct, f"random512-20-0 · A* (Octile): {r_oct.nodes_expanded} expanded"),
        ("random_20_weighted_2_0", r_w20, f"random512-20-0 · Weighted A* (w=2.0): {r_w20.nodes_expanded} expanded"),
    ]
    for stem, res, title in items:
        _save_both(
            out,
            stem,
            grid,
            res,
            labels=[f"length {res.length:.1f} · {res.nodes_expanded} expanded"],
            title=title,
            show_explored=True,
        )

    _horizontal_panel(
        [
            out / "random_20_dijkstra.png",
            out / "random_20_astar.png",
            out / "random_20_weighted_2_0.png",
        ],
        out / "random_20_ablation_panel.png",
    )

    if make_video:
        animate_trace(grid, r_oct, video / f"random_20_astar.{ext}", fps=20, max_frames=90,
                      hold_frames=20, title="A* (Octile) on random512-20-0")
        animate_trace(grid, r_w20, video / f"random_20_weighted_2_0.{ext}", fps=20, max_frames=90,
                      hold_frames=20, title="Weighted A* (w=2.0) on random512-20-0")

    print(
        f"random (random512-20-0, case {case.case_id}, opt={case.optimal_length:.3f}): "
        f"zero={r_zero.length:.3f} ({r_zero.nodes_expanded}), "
        f"oct={r_oct.length:.3f} ({r_oct.nodes_expanded}), "
        f"w2.0={r_w20.length:.3f} ({r_w20.nodes_expanded})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "assets" / "p1")
    parser.add_argument("--video", type=Path, default=ROOT / "results" / "p1")
    parser.add_argument("--format", choices=("gif", "mp4"), default="gif")
    parser.add_argument("--no-video", action="store_true", help="Skip trace animations")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.video.mkdir(parents=True, exist_ok=True)

    make_video = not args.no_video
    corner_cutting(args.out)
    heuristic_ablation(args.out, args.video, args.format, make_video)
    arena(args.out, args.video, args.format, make_video)
    rooms(args.out, args.video, args.format, make_video)
    random_map(args.out, args.video, args.format, make_video)


if __name__ == "__main__":
    main()
