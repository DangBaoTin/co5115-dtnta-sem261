"""Download script for the chosen MovingAI benchmark maps (Owner: P5)."""

from __future__ import annotations

from pathlib import Path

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


def download_all(target_dir: str | Path = Path(__file__).parent) -> None:
    """Download the benchmark `.map` and `.scen` files into ``target_dir``."""
    raise NotImplementedError("download_all is owned by P5 and not implemented yet.")


if __name__ == "__main__":
    download_all()
