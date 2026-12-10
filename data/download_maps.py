"""Download script for the chosen MovingAI benchmark maps (Owner: P5)."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from src.core.movingai import load_map, load_scen, validate_scenario

TUNING_MAPS: dict[str, tuple[str, ...]] = {
    "random": ("random512-10-0", "random512-20-0", "random512-30-0"),
    "rooms": ("8room_000", "32room_000"),
}

REPORT_MAPS: dict[str, tuple[str, ...]] = {
    "random": (
        "random512-10-1",
        "random512-10-2",
        "random512-10-3",
        "random512-20-1",
        "random512-20-2",
        "random512-20-3",
        "random512-30-1",
        "random512-30-2",
        "random512-30-3",
    ),
    "rooms": (
        "8room_001",
        "8room_002",
        "8room_003",
        "16room_001",
        "16room_002",
        "16room_003",
        "32room_001",
        "32room_002",
        "32room_003",
        "64room_001",
        "64room_002",
        "64room_003",
    ),
}

TINY_MAPS: tuple[str, ...] = ("arena", "den201d", "den009d")

SCALING_MAPS: tuple[str, ...] = ("Berlin_0_256", "Berlin_0_512", "Berlin_0_1024")


DEFAULT_ROOT = Path(__file__).resolve().parent / "maps"
BASE_URL = "https://movingai.com/benchmarks"
DATASETS = {
    "tuning": {"random": TUNING_MAPS["random"], "room": TUNING_MAPS["rooms"]},
    "report": {"random": REPORT_MAPS["random"], "room": REPORT_MAPS["rooms"]},
    "tiny": {"dao": TINY_MAPS},
    "scaling": {"street": SCALING_MAPS},
}


def _ensure_file(folder: Path, filename: str, names: set[str], url: str, parse):
    destination = folder / filename
    if destination.is_file():
        try:
            return parse(destination)
        except (ValueError, UnicodeError):
            pass

    archive_path = folder / url.rsplit("/", 1)[-1]
    if archive_path.is_file():
        archive_data = archive_path.read_bytes()
    else:
        with urlopen(url, timeout=30) as response:
            archive_data = response.read()
    with ZipFile(BytesIO(archive_data)) as archive:
        matches = [entry for entry in archive.namelist() if PurePosixPath(entry).name in names]
        if len(matches) != 1:
            raise ValueError(f"{url}: expected one archive member among {sorted(names)}")
        payload = archive.read(matches[0])

    with NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as stream:
        staging = Path(stream.name)
        stream.write(payload)
    try:
        value = parse(staging)
        staging.replace(destination)
        return value
    finally:
        staging.unlink(missing_ok=True)


def download_all(
    target_dir: str | Path = DEFAULT_ROOT,
    *,
    dataset: str | None = None,
    map_names: tuple[str, ...] = (),
) -> list[Path]:
    """Download selected pairs into per-dataset folders and validate each pair."""
    datasets = (dataset,) if dataset else DATASETS
    selected = [
        (group, source, name)
        for group in datasets
        for source, names in DATASETS[group].items()
        for name in names
        if not map_names or name in map_names
    ]
    missing = set(map_names) - {name for _, _, name in selected}
    if missing:
        raise ValueError(f"Unknown maps for the dataset selection: {', '.join(sorted(missing))}")
    downloaded = []
    for group, source, name in selected:
        folder = Path(target_dir) / group
        folder.mkdir(parents=True, exist_ok=True)
        map_name = f"{name}.map"
        prefix = f"{BASE_URL}/{source}/{map_name}"
        grid = _ensure_file(folder, map_name, {map_name}, f"{prefix}.zip", load_map)

        def parse_scenarios(path):
            scenarios = load_scen(path)
            if not scenarios:
                raise ValueError(f"{path}: empty scenario file")
            for case in scenarios:
                validate_scenario(folder / map_name, grid, case)
            return scenarios

        scen_name = f"{map_name}.scen"
        _ensure_file(folder, scen_name, {scen_name, f"{name}.scen"},
                     f"{prefix}-scen.zip", parse_scenarios)
        downloaded.append(folder / map_name)
    return downloaded


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", dest="dataset", choices=DATASETS)
    parser.add_argument("--map", dest="maps", action="append", default=[])
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    for path in download_all(args.target_dir, dataset=args.dataset, map_names=tuple(args.maps)):
        print(f"Validated {path.name} and {path.name}.scen in {path.parent.name}/")
