"""MovingAI ``.map`` and ``.scen`` file parser (Owner: P5)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from src.core.grid import Grid
from src.core.result import Cell


@dataclass(frozen=True)
class Scenario:
    """Single test case parsed from a MovingAI ``.scen`` file."""

    bucket: int
    map_name: str
    map_width: int
    map_height: int
    start: Cell
    goal: Cell
    optimal_length: float
    case_id: int = -1


def load_map(path: str | Path) -> Grid:
    """Read an octile map using the terrain rules defined by Grid."""
    path = Path(path)
    with path.open(encoding="utf-8-sig") as stream:
        if stream.readline().split() != ["type", "octile"]:
            raise ValueError(f"{path}:1: expected 'type octile'")

        dimensions = {}
        for line_no in (2, 3):
            fields = stream.readline().split()
            if len(fields) != 2 or fields[0] not in {"width", "height"}:
                raise ValueError(f"{path}:{line_no}: expected width or height")
            key, value = fields
            if key in dimensions or not value.isascii() or not value.isdecimal() or int(value) <= 0:
                raise ValueError(f"{path}:{line_no}: invalid or repeated {key}: {value}")
            dimensions[key] = int(value)

        if stream.readline().strip() != "map":
            raise ValueError(f"{path}:4: expected 'map' before terrain rows")
        rows = [line.rstrip("\r\n") for line in stream]

    width, height = dimensions["width"], dimensions["height"]
    if len(rows) != height:
        raise ValueError(f"{path}: expected {height} terrain rows, got {len(rows)}")
    for line_no, row in enumerate(rows, start=5):
        if len(row) != width:
            raise ValueError(f"{path}:{line_no}: expected width {width}, got {len(row)}")
    try:
        return Grid.from_strings(rows)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_scen(path: str | Path) -> list[Scenario]:
    """Read version 1 scenarios with zero-based IDs in data-row order."""
    path = Path(path)
    scenarios = []
    with path.open(encoding="utf-8-sig") as stream:
        if stream.readline().split() not in (["version", "1"], ["version", "1.0"]):
            raise ValueError(f"{path}:1: expected 'version 1'")
        for line_no, line in enumerate(stream, start=2):
            fields = line.split()
            if not fields:
                continue
            where = f"{path}:{line_no}"
            if len(fields) != 9:
                raise ValueError(f"{where}: expected 9 fields, got {len(fields)}")
            try:
                bucket = int(fields[0])
                width, height, sx, sy, gx, gy = map(int, fields[2:8])
                length = float(fields[8])
            except ValueError as exc:
                raise ValueError(f"{where}: invalid numeric field: {exc}") from exc
            if bucket < 0 or width <= 0 or height <= 0:
                raise ValueError(f"{where}: invalid bucket or map dimensions")
            if not (0 <= sx < width and 0 <= sy < height and
                    0 <= gx < width and 0 <= gy < height):
                raise ValueError(f"{where}: start or goal outside {width} x {height} map")
            if not math.isfinite(length) or length < 0:
                raise ValueError(f"{where}: optimal length must be finite and nonnegative")
            scenarios.append(Scenario(
                bucket, fields[1], width, height, (sx, sy), (gx, gy), length,
                case_id=len(scenarios),
            ))
    return scenarios


def validate_scenario(map_path: Path, grid: Grid, case: Scenario) -> None:
    """Check the map identity, dimensions, and endpoints for a scenario."""
    name = case.map_name.replace("\\", "/").rsplit("/", 1)[-1]
    if (name, case.map_width, case.map_height) != (map_path.name, grid.width, grid.height):
        raise ValueError(f"Scenario {case.case_id} does not match {map_path.name}")
    if not (grid.in_bounds(case.start) and grid.in_bounds(case.goal)):
        raise ValueError(f"Endpoint outside map in scenario {case.case_id}")
    if not (grid.is_free(case.start) and grid.is_free(case.goal)):
        raise ValueError(f"Blocked endpoint in scenario {case.case_id}")
