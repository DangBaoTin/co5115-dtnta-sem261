"""Capture benchmark code identity, software versions and host measurements."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("numpy", "scipy", "matplotlib", "pandas", "PyYAML", "pytest")


def _git(*args):
    try:
        return subprocess.run(
            ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT), *args],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def code_revision():
    paths = sorted((ROOT / "src/core").glob("*.py")) + sorted((ROOT / "src/algorithms").glob("*.py"))
    paths += [ROOT / "experiments" / module for module in ("run.py", "worker.py", "repro.py")]
    sources = {path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8-sig") for path in paths}
    code_id = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    return code_id


def _ram_bytes():
    try:
        if os.name == "nt":
            import ctypes

            kib = ctypes.c_ulonglong()
            if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib)):
                return kib.value * 1024
            return None
        if sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5))
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (OSError, AttributeError, ValueError, subprocess.SubprocessError):
        return None


def _cpu_model():
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                name, _, value = line.partition(":")
                if name.strip() == "model name":
                    return value.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def environment():
    """Return comparable hardware and software fields without importing libraries."""
    libraries = {}
    for package in PACKAGES:
        try:
            libraries[package] = version(package)
        except PackageNotFoundError:
            libraries[package] = None
    return {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "ram_bytes": _ram_bytes(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "libraries": libraries,
    }


def metadata(path, code_id, mode, *, append=False):
    """Keep one environment per CSV and retain the source revision for each campaign."""
    host = environment()
    identity = hashlib.sha256(json.dumps(host, sort_keys=True).encode()).hexdigest()
    record = {
        "environment_id": identity,
        "environment": host,
        "measurement_methods": {},
        "code_revisions": {},
    }
    if append and path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["environment_id"] != identity:
            raise ValueError("Results belong to a different environment; choose a new output CSV")
    methods = {
        "timing": "perf_counter, whole solver call including internal preparation",
        "tracemalloc": "peak bytes of tracked Python allocations within the solver call",
        "cProfile": "function timings with instrumentation; memory unmeasured",
    }
    record["measurement_methods"][mode] = methods[mode]
    if code_id not in record["code_revisions"]:
        status = _git("status", "--porcelain")
        record["code_revisions"][code_id] = {
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(status) if status is not None else None,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    return record
