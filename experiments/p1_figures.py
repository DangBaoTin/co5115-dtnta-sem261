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

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from PIL import Image  # noqa: E402

from src.algorithms import astar, jps  # noqa: E402
from src.core import Grid, euclidean, octile, zero  # noqa: E402
from src.core.movingai import load_map, load_scen  # noqa: E402
from src.viz.draw import GOAL_COLOR, PATH_COLORS, START_COLOR, animate_trace, draw_path  # noqa: E402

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


def path_symmetry(out: Path) -> None:
    """Illustrate open-space path symmetry vs JPS canonical jump points (9x6 empty grid)."""
    width, height = 9, 6
    grid = Grid.from_strings(["." * width for _ in range(height)])
    start, goal = (1, 4), (7, 1)

    r_astar = astar.solve(grid, start, goal, heuristic=octile, record_trace=True)
    r_jps = jps.solve(grid, start, goal, record_trace=True)
    expected_len = 3.0 + 3.0 * math.sqrt(2.0)

    assert math.isclose(r_jps.length, expected_len, abs_tol=1e-9), (
        f"path_symmetry: expected JPS length {expected_len:.6f}, got {r_jps.length:.6f}"
    )
    assert math.isclose(r_astar.length, r_jps.length, abs_tol=1e-9), (
        f"path_symmetry: expected A* length {r_jps.length:.6f}, got {r_astar.length:.6f}"
    )
    assert r_jps.trace == [(1, 4), (4, 1)], (
        f"path_symmetry: unexpected JPS trace {r_jps.trace!r}"
    )

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=180)

    for ax in (ax_l, ax_r):
        ax.set_facecolor("white")
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(axis="both", labelsize=8, colors="#444440")
        for x_line in range(width + 1):
            ax.axvline(x_line, color="#d3d1c7", linewidth=0.55, alpha=0.85, zorder=1.5)
        for y_line in range(height + 1):
            ax.axhline(y_line, color="#d3d1c7", linewidth=0.55, alpha=0.85, zorder=1.5)
        for spine in ax.spines.values():
            spine.set_edgecolor("#a8a69e")
            spine.set_linewidth(0.8)

    # --- Left panel: 20 equal-cost optimal paths inside the symmetric parallelogram ---
    ax_l.set_title("(a) Path symmetry: 20 equal-cost optimal paths", fontsize=10.5, pad=8)

    sym_cells = {(1 + k + m, 4 - k) for k in range(4) for m in range(4)}
    for cx, cy in sym_cells:
        ax_l.add_patch(
            Rectangle((cx, cy), 1, 1, facecolor="#185FA5", alpha=0.12, edgecolor="none", zorder=1)
        )

    def centers(cells: Sequence[tuple[int, int]], offsets: Sequence[tuple[float, float]] | None = None):
        if offsets is None:
            return [c[0] + 0.5 for c in cells], [c[1] + 0.5 for c in cells]
        return [c[0] + 0.5 + o[0] for c, o in zip(cells, offsets)], [
            c[1] + 0.5 + o[1] for c, o in zip(cells, offsets)
        ]

    p_diag = [(1, 4), (2, 3), (3, 2), (4, 1), (5, 1), (6, 1), (7, 1)]
    p_inter = [(1, 4), (2, 4), (3, 3), (4, 3), (5, 2), (6, 2), (7, 1)]
    p_straight = [(1, 4), (2, 4), (3, 4), (4, 4), (5, 3), (6, 2), (7, 1)]

    # Slight offsets only where Interleaved and Straight-first share an edge.
    off_inter = [(0.0, -0.05), (0.0, -0.05), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-0.04, -0.04), (-0.04, -0.04)]
    off_straight = [(0.0, 0.06), (0.0, 0.06), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.04, 0.04), (0.04, 0.04)]

    ax_l.plot(
        *centers(p_straight, off_straight),
        color=PATH_COLORS[1],
        linestyle="-.",
        linewidth=2.2,
        solid_joinstyle="round",
        zorder=3,
        label="Straight then diag (len 7.243)",
    )
    ax_l.plot(
        *centers(p_inter, off_inter),
        color=PATH_COLORS[2],
        linestyle="--",
        linewidth=2.2,
        solid_joinstyle="round",
        zorder=4,
        label="Interleaved (len 7.243)",
    )
    ax_l.plot(
        *centers(p_diag),
        color=PATH_COLORS[0],
        linestyle="-",
        linewidth=2.6,
        solid_joinstyle="round",
        zorder=5,
        label="Diag then straight (len 7.243)",
    )

    ax_l.legend(
        handles=[
            Line2D([0], [0], color=PATH_COLORS[0], lw=2.6, ls="-", label="Diag then straight (len 7.243)"),
            Line2D([0], [0], color=PATH_COLORS[2], lw=2.2, ls="--", label="Interleaved (len 7.243)"),
            Line2D([0], [0], color=PATH_COLORS[1], lw=2.2, ls="-.", label="Straight then diag (len 7.243)"),
            Patch(facecolor="#185FA5", alpha=0.20, edgecolor="none", label="Equal-$f$ optimal region (16 cells)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=7.6,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    # --- Right panel: JPS canonical jump path (2 jump points expanded) ---
    ax_r.set_title("(b) JPS canonical path: 2 jump points expanded", fontsize=10.5, pad=8)

    for cx, cy in r_jps.trace:
        ax_r.add_patch(
            Rectangle((cx, cy), 1, 1, facecolor=PATH_COLORS[0], alpha=0.22, edgecolor="none", zorder=1)
        )

    # Failed orthogonal probe scans launched from intermediate diagonal steps (2,3) and (3,2)
    probe_kw = dict(arrowstyle="-|>", color="#7a7a75", linestyle=":", linewidth=1.15, mutation_scale=8, zorder=2)
    for px, py in ((2, 3), (3, 2)):
        ax_r.annotate("", xy=(width - 0.12, py + 0.5), xytext=(px + 0.5, py + 0.5), arrowprops=probe_kw)
        ax_r.annotate("", xy=(px + 0.5, 0.12), xytext=(px + 0.5, py + 0.5), arrowprops=probe_kw)
    # Failed upward scan from jump point (4, 1)
    ax_r.annotate("", xy=(4.5, 0.12), xytext=(4.5, 1.5), arrowprops=probe_kw)

    # Successful horizontal sub-jump from (4, 1) finding goal G (drawn slightly below the jump arrow)
    ax_r.annotate(
        "",
        xy=(7.35, 1.78),
        xytext=(4.5, 1.78),
        arrowprops=dict(arrowstyle="-|>", color="#185FA5", linestyle="--", linewidth=1.5, mutation_scale=9, zorder=3),
    )
    ax_r.text(
        5.95,
        2.12,
        "scan finds G",
        fontsize=7.3,
        color="#185FA5",
        ha="center",
        va="center",
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.0),
        zorder=5,
    )

    # Canonical JPS jump arrows
    jump_kw = dict(
        arrowstyle="-|>",
        color=PATH_COLORS[0],
        linewidth=2.7,
        mutation_scale=13,
        shrinkA=9,
        shrinkB=9,
        zorder=5,
    )
    ax_r.annotate("", xy=(4.5, 1.5), xytext=(1.5, 4.5), arrowprops=jump_kw)
    ax_r.annotate("", xy=(7.5, 1.5), xytext=(4.5, 1.5), arrowprops=jump_kw)

    ax_r.text(
        2.58,
        2.78,
        "diagonal jump",
        fontsize=7.8,
        color=PATH_COLORS[0],
        fontweight="bold",
        rotation=45,
        ha="center",
        va="center",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2),
        zorder=6,
    )
    ax_r.text(
        6.0,
        0.95,
        "straight jump",
        fontsize=7.8,
        color=PATH_COLORS[0],
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2),
        zorder=6,
    )

    # Intermediate jump-point diamond marker + label
    ax_r.scatter(
        [4.5],
        [1.5],
        marker="D",
        s=125,
        facecolor=PATH_COLORS[0],
        edgecolor="white",
        linewidth=1.2,
        zorder=6,
    )
    ax_r.annotate(
        "JP (4, 1)",
        xy=(4.36, 1.38),
        xytext=(3.28, 0.78),
        fontsize=7.6,
        fontweight="bold",
        color="#2c2c2a",
        ha="center",
        va="center",
        bbox=dict(facecolor="white", alpha=0.98, edgecolor="#d3d1c7", linewidth=0.6, boxstyle="round,pad=0.2"),
        arrowprops=dict(arrowstyle="-", color="#7a7a75", linewidth=0.8),
        zorder=7,
    )

    ax_r.legend(
        handles=[
            Line2D([0], [0], color=PATH_COLORS[0], lw=2.6, ls="-", label="JPS jump segment"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor=PATH_COLORS[0],
                   markeredgecolor="white", markersize=7.5, label="Expanded jump point"),
            Line2D([0], [0], color="#7a7a75", lw=1.2, ls=":", label="Failed orthogonal scan"),
            Line2D([0], [0], color="#185FA5", lw=1.5, ls="--", label="Scan discovering goal"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=7.6,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    # Shared S and G markers on both panels
    for ax in (ax_l, ax_r):
        for cell, color, text in ((start, START_COLOR, "S"), (goal, GOAL_COLOR, "G")):
            ax.scatter(
                [cell[0] + 0.5],
                [cell[1] + 0.5],
                s=190,
                color=color,
                edgecolors="white",
                linewidths=1.1,
                zorder=7,
            )
            ax.text(
                cell[0] + 0.5,
                cell[1] + 0.5,
                text,
                color="white",
                fontsize=8.5,
                ha="center",
                va="center",
                fontweight="bold",
                zorder=8,
            )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24, wspace=0.14)
    pdf_path = out / "path_symmetry.pdf"
    png_path = out / "path_symmetry.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    print(
        f"path_symmetry: length {r_jps.length:.3f}, "
        f"astar_expanded={r_astar.nodes_expanded}, "
        f"jps_expanded={r_jps.nodes_expanded}, "
        f"jps_trace={r_jps.trace}"
    )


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
    path_symmetry(args.out)
    heuristic_ablation(args.out, args.video, args.format, make_video)
    arena(args.out, args.video, args.format, make_video)
    rooms(args.out, args.video, args.format, make_video)
    random_map(args.out, args.video, args.format, make_video)


if __name__ == "__main__":
    main()
