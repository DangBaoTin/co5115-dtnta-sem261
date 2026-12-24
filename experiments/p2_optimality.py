"""Theta* optimality gap against the exact any-angle optimum (Owner: P2).

The exact optimum under our line-of-sight rule is the shortest path in the
visibility graph whose vertices are all free cell centres and whose edges join
every pair of mutually visible cells. Building it costs O(|V|^2) line-of-sight
checks, so we use small square windows cut from MovingAI tuning maps.

Run from the repository root (needs the two tuning maps):

    python -m data.download_maps --set tuning --map random512-10-0
    python -m data.download_maps --set tuning --map 32room_000
    python -m experiments.p2_optimality --count 200 --size 32

These flags reproduce the table in the report; the defaults are a smaller run.
Writes one row per instance to ``results/p2/optimality.csv`` and prints a
summary per map family.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
import random
import statistics
from pathlib import Path

from src.algorithms import astar, theta_star
from src.core import Grid
from src.core.geometry import count_turns, line_of_sight, total_turning_angle
from src.core.movingai import load_map

ROOT = Path(__file__).resolve().parents[1]
MAPS = {
    "random": ROOT / "data" / "maps" / "tuning" / "random512-10-0.map",
    "rooms": ROOT / "data" / "maps" / "tuning" / "32room_000.map",
}


def visibility_optimum(grid: Grid, start, goal) -> float:
    """Shortest any-angle length: Dijkstra over all mutually visible free cells."""
    cells = [
        (x, y) for y in range(grid.height) for x in range(grid.width) if grid.is_free((x, y))
    ]
    dist = {start: 0.0}
    heap = [(0.0, start)]
    done: set = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        if u == goal:
            return d
        done.add(u)
        for v in cells:
            if v in done:
                continue
            nd = d + math.hypot(v[0] - u[0], v[1] - u[1])
            if nd < dist.get(v, math.inf) and line_of_sight(grid, u, v):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return math.inf


def window(grid: Grid, x0: int, y0: int, size: int) -> Grid:
    rows = [
        "".join("." if grid.is_free((x, y)) else "@" for x in range(x0, x0 + size))
        for y in range(y0, y0 + size)
    ]
    return Grid.from_strings(rows)


def instances(full: Grid, rng: random.Random, count: int, size: int, min_dist: float):
    made = 0
    while made < count:
        x0 = rng.randrange(0, full.width - size)
        y0 = rng.randrange(0, full.height - size)
        grid = window(full, x0, y0, size)
        free = [(x, y) for y in range(size) for x in range(size) if grid.is_free((x, y))]
        if len(free) < 2:
            continue
        start, goal = rng.sample(free, 2)
        if math.dist(start, goal) < min_dist:
            continue
        reference = astar.solve(grid, start, goal)
        if not reference.success:
            continue
        made += 1
        yield (x0, y0), grid, start, goal, reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=100, help="instances per map family")
    parser.add_argument("--size", type=int, default=20, help="window side length in cells")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "p2" / "optimality.csv")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for family, path in MAPS.items():
        full = load_map(path)
        rng = random.Random(f"{args.seed}-{family}")
        for (x0, y0), grid, start, goal, a in instances(full, rng, args.count, args.size, args.size / 2):
            t = theta_star.solve(grid, start, goal)
            opt = visibility_optimum(grid, start, goal)
            rows.append({
                "family": family, "x0": x0, "y0": y0, "start": start, "goal": goal,
                "astar": a.length, "theta": t.length, "optimal": opt,
                "theta_gap_opt_pct": 100 * (t.length - opt) / opt,
                "theta_gap_astar_pct": 100 * (t.length - a.length) / a.length,
                "astar_gap_opt_pct": 100 * (a.length - opt) / opt,
                "astar_turns": count_turns(a.path), "theta_turns": count_turns(t.path),
                "astar_turn_rad": total_turning_angle(a.path),
                "theta_turn_rad": total_turning_angle(t.path),
                "astar_expanded": a.nodes_expanded, "theta_expanded": t.nodes_expanded,
            })

    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def q(values, p):
        return statistics.quantiles(values, n=4, method="inclusive")[p] if len(values) > 1 else values[0]

    print(f"{'family':8} {'n':>4} {'Theta*=opt':>10} {'gap_opt med':>11} {'IQR':>15} {'max':>6} "
          f"{'gap_A* med':>10} {'A* gap_opt med':>14} {'turns A*/T*':>12} {'rad A*/T*':>11}")
    for family in MAPS:
        sub = [r for r in rows if r["family"] == family]
        g = [r["theta_gap_opt_pct"] for r in sub]
        ga = [r["theta_gap_astar_pct"] for r in sub]
        ao = [r["astar_gap_opt_pct"] for r in sub]
        exact = sum(1 for v in g if v < 1e-9)
        print(f"{family:8} {len(sub):>4} {exact:>10} {statistics.median(g):>11.3f} "
              f"[{q(g,0):.3f}, {q(g,2):.3f}] {max(g):>6.2f} {statistics.median(ga):>10.2f} "
              f"{statistics.median(ao):>14.2f} "
              f"{statistics.median([r['astar_turns'] for r in sub]):>5.0f}/"
              f"{statistics.median([r['theta_turns'] for r in sub]):<5.0f} "
              f"{statistics.median([r['astar_turn_rad'] for r in sub]):>5.2f}/"
              f"{statistics.median([r['theta_turn_rad'] for r in sub]):<5.2f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
