"""Build benchmark tables and publication figures from runner CSV files."""

from __future__ import annotations

import argparse
import json
import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from experiments.stats import astar_baselines, read_trials, write_report, write_table


ALGORITHM_NAMES = {"astar": "A*", "aco": "ACO", "theta_star": "Theta*",
                   "hybrid_aco_astar": "Hybrid ACO–A*", "jps": "JPS"}
COLORS = ("#2563a6", "#c55a11", "#138168", "#753d9a", "#995661", "#526629")
COST_COLUMNS = ("family", "algorithm", "config_id", "time_s", "n_eligible", "n_with_cost",
                "median_cost_pct", "q1_cost_pct", "q3_cost_pct")
SCALING_COLUMNS = ("algorithm", "config_id", "side_cells", "n_cases", "n_runs", "n_valid",
                   "n_timed", "n_timed_cases", "median_runtime_s")
FIT_COLUMNS = ("algorithm", "config_id", "n_sizes", "min_side_cells", "max_side_cells",
               "slope", "log_intercept", "r_squared")


def _labels(keys):
    counts = Counter(algorithm for algorithm, _ in keys)
    return {
        (algorithm, config): ALGORITHM_NAMES.get(algorithm, algorithm) + (
            f" [{config[:8]}]" if counts[algorithm] > 1 else ""
        )
        for algorithm, config in keys
    }


def _save(figure, path, note):
    if note:
        figure.suptitle(f"{figure.get_suptitle()}\n{note}")
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def _panels(families, width=4.7):
    figure, axes = plt.subplots(1, max(1, len(families)), figsize=(max(1, len(families)) * width, 4.2),
                               squeeze=False, layout="constrained")
    return figure, axes[0]


def _empty(axis, message):
    axis.set_axis_off()
    axis.text(0.5, 0.5, message, va="center", ha="center", wrap=True, transform=axis.transAxes)


def _decorate(axis, ylabel, xlabel=None):
    axis.set_ylabel(ylabel)
    if xlabel:
        axis.set_xlabel(xlabel)
    axis.grid(axis="y", color="#d9dfe7", linewidth=0.7)
    axis.set_axisbelow(True)


def _legend(axis):
    if axis.get_legend_handles_labels()[0]:
        axis.legend(frameon=False, fontsize=8)


def _family_boxplot(cases, families, labels, colors, directory, note):
    figure, axes = _panels(families)
    figure.suptitle("Path length by map family")
    if not families:
        _empty(axes[0], "No timing rows")
    for family, axis in zip(families, axes):
        groups = defaultdict(list)
        for row in cases:
            if row["family"] == family and row["length_median"] is not None:
                groups[row["algorithm"], row["config_id"]].append(row["length_median"])
        axis.set_title(family.capitalize())
        if not groups:
            _empty(axis, "No validated paths")
            continue
        keys = sorted(groups)
        artists = axis.boxplot([groups[key] for key in keys], patch_artist=True,
                              medianprops={"color": "#172331", "linewidth": 1.5})
        for box, key in zip(artists["boxes"], keys, strict=True):
            box.set_facecolor(colors[key])
            box.set_alpha(0.6)
        axis.set_xticks(range(1, len(keys) + 1), [labels[key] for key in keys], rotation=25, ha="right")
        _decorate(axis, "Median path length per case (grid units)")
    return _save(figure, directory / "path_length_boxplot.png", note)


def _gap_by_map(cases, labels, colors, directory, note):
    figure, axes = _panels(["random", "rooms"])
    figure.suptitle("Path length gap vs. 8-connected A*")
    specifications = (
        ({"random"}, r"^random\d+-(\d+)-", "Random", "Nominal wall density (%)"),
        ({"rooms", "room"}, r"^(\d+)room_", "Rooms", "Room side length (cells)"),
    )
    for axis, (families, pattern, title, xlabel) in zip(axes, specifications, strict=True):
        axis.set_title(title)
        groups = defaultdict(lambda: defaultdict(list))
        for row in cases:
            match = re.match(pattern, row["map_name"], re.IGNORECASE)
            if row["family"] in families and match and row["gap_pct_median"] is not None:
                groups[row["algorithm"], row["config_id"]][int(match.group(1))].append(row["gap_pct_median"])
        if not groups:
            _empty(axis, "No matched A* baselines and validated paths")
            continue
        xticks = set()
        for key, values in sorted(groups.items()):
            x = sorted(values)
            q1, center, q3 = np.asarray([np.percentile(values[point], [25, 50, 75]) for point in x]).T
            axis.plot(x, center, marker="o", color=colors[key], label=labels[key])
            axis.fill_between(x, q1, q3, alpha=0.16, color=colors[key])
            xticks.update(x)
        axis.axhline(0, color="#536071", linewidth=0.8, linestyle="--")
        axis.set_xticks(sorted(xticks))
        _decorate(axis, "Optimality gap (%)", xlabel)
        _legend(axis)
    return _save(figure, directory / "gap_by_map.png", note)


def _success_plot(summary, families, labels, colors, directory, note):
    figure, axes = _panels(families)
    figure.suptitle("Success rate on all primary attempts")
    if not families:
        _empty(axes[0], "No timing rows")
    for family, axis in zip(families, axes):
        rows = [row for row in summary if row["family"] == family and row["n_runs"]]
        keys = [(row["algorithm"], row["config_id"]) for row in rows]
        axis.set_title(family.capitalize())
        if not rows:
            _empty(axis, "No primary attempts")
            continue
        rates = [row["success_rate"] * 100 for row in rows]
        positions = range(len(rows))
        axis.bar(positions, rates, color=[colors[key] for key in keys], width=0.66)
        axis.set_xticks(positions, [labels[key] for key in keys], rotation=25, ha="right")
        axis.set_ylim(0, 112)
        axis.set_yticks(range(0, 101, 25))
        for index, (row, rate) in enumerate(zip(rows, rates, strict=True)):
            axis.text(index, rate + 2, f"{row['n_valid']}/{row['n_runs']}", ha="center", fontsize=8)
        _decorate(axis, "Validated successes (%)")
    return _save(figure, directory / "success_rate.png", note)


def _run_history(trial, baseline):
    if trial.valid_length is None:
        return [], []
    if trial.history is None:
        raw = [] if trial.runtime_s is None else [(trial.runtime_s, trial.valid_length)]
    else:
        try:
            raw = json.loads(trial.history.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read cost history for run {trial.run_id}: {trial.history.name}") from exc
    points = sorted((float(time), float(cost)) for time, cost in raw)
    times, costs = [], []
    best = math.inf
    for time, cost in points:
        if math.isfinite(time) and time >= 0 and math.isfinite(cost) and 0 <= cost < best:
            best = cost
            times.append(time)
            costs.append(100 * best / baseline)
    return times, costs


def cost_time_rows(trials):
    """Sample best-cost histories on a common time grid within each family."""
    baselines = astar_baselines(trials)
    groups = defaultdict(lambda: defaultdict(list))
    for trial in trials:
        baseline = baselines.get(trial.case_key)
        if trial.measurement == "timing" and trial.repetition == 0 and baseline is not None and baseline > 0:
            groups[trial.family][trial.solver_key].append(trial)
    rows = []
    for family, solvers in sorted(groups.items()):
        all_trials = [trial for group in solvers.values() for trial in group]
        limits = [trial.max_time_s for trial in all_trials if trial.max_time_s is not None]
        horizon = min(limits) if limits else max((trial.runtime_s or 0 for trial in all_trials), default=0)
        clock = np.linspace(0, horizon, 101) if horizon else [0.0]
        for (algorithm, config_id), group in sorted(solvers.items()):
            histories = [_run_history(trial, baselines[trial.case_key]) for trial in group]
            for time in clock:
                values = []
                for timestamps, costs in histories:
                    index = bisect_right(timestamps, time) - 1
                    if index >= 0:
                        values.append(costs[index])
                if values:
                    q1, center, q3 = (float(value) for value in np.percentile(values, (25, 50, 75)))
                else:
                    q1 = center = q3 = None
                rows.append(dict(family=family, algorithm=algorithm, config_id=config_id,
                                 time_s=float(time), n_eligible=len(group), n_with_cost=len(values),
                                 median_cost_pct=center, q1_cost_pct=q1, q3_cost_pct=q3))
    return rows


def _cost_plot(rows, families, labels, colors, directory, note):
    figure, axes = _panels(families)
    figure.suptitle("Best cost over time among runs with an incumbent")
    if not families:
        _empty(axes[0], "No timing rows")
    for family, axis in zip(families, axes):
        series = defaultdict(list)
        for row in rows:
            if row["family"] == family:
                series[row["algorithm"], row["config_id"]].append(row)
        axis.set_title(family.capitalize())
        if not any(row["n_with_cost"] for group in series.values() for row in group):
            _empty(axis, "No cost observations with a verified A* baseline")
            continue
        for key, values in sorted(series.items()):
            if not any(row["n_with_cost"] for row in values):
                continue
            x = [row["time_s"] for row in values]
            band = np.array([[row[field] for row in values] for field in
                             ("q1_cost_pct", "median_cost_pct", "q3_cost_pct")], dtype=float)
            axis.step(x, band[1], where="post", color=colors[key], label=labels[key])
            axis.fill_between(x, band[0], band[2], step="post", color=colors[key], alpha=0.16)
        axis.axhline(100, color="#536071", linewidth=0.8, linestyle="--")
        _decorate(axis, "Best cost (% of A* length)", "Solver time (s)")
        _legend(axis)
    return _save(figure, directory / "cost_time.png", note)


def scaling_rows(trials):
    """Group Berlin timing runs by map side and fit log-log slopes."""
    groups = defaultdict(list)
    for trial in trials:
        if (trial.measurement == "timing" and trial.width and trial.width == trial.height
                and re.fullmatch(r"Berlin_0_\d+\.map", trial.map_name, re.IGNORECASE)):
            groups[*trial.solver_key, trial.width].append(trial)
    points = []
    for (algorithm, config_id, side), group in sorted(groups.items()):
        primary = [trial for trial in group if trial.repetition == 0]
        case_times = defaultdict(list)
        for trial in group:
            if trial.valid_length is not None and trial.runtime_s is not None and trial.runtime_s > 0:
                case_times[trial.case_key].append(trial.runtime_s)
        times = [median(values) for values in case_times.values()]
        points.append(dict(
            algorithm=algorithm, config_id=config_id, side_cells=side,
            n_cases=len({trial.case_key for trial in primary}), n_runs=len(primary),
            n_valid=sum(trial.valid_length is not None for trial in primary),
            n_timed=sum(len(values) for values in case_times.values()),
            n_timed_cases=len(times), median_runtime_s=median(times) if times else None,
        ))
    observed = defaultdict(list)
    for point in points:
        series = observed[point["algorithm"], point["config_id"]]
        if point["median_runtime_s"] is not None:
            series.append(point)
    fits = []
    for (algorithm, config_id), series in sorted(observed.items()):
        sizes = [point["side_cells"] for point in series]
        slope = intercept = r_squared = None
        if len(sizes) >= 2:
            x = np.log(sizes)
            y = np.log([point["median_runtime_s"] for point in series])
            coefficients = np.polyfit(x, y, 1)
            slope, intercept = (float(value) for value in coefficients)
            total_variation = float(np.sum((y - y.mean()) ** 2))
            if total_variation > 0:
                r_squared = float(1 - np.sum((y - np.polyval(coefficients, x)) ** 2) / total_variation)
        fits.append(dict(algorithm=algorithm, config_id=config_id, n_sizes=len(sizes),
                         min_side_cells=min(sizes, default=None), max_side_cells=max(sizes, default=None),
                         slope=slope, log_intercept=intercept, r_squared=r_squared))
    return points, fits


def _scaling_plot(points, fits, colors, directory, note):
    figure, axes = _panels(["Berlin"], width=6.0)
    axis = axes[0]
    figure.suptitle("Berlin runtime scaling")
    groups = defaultdict(list)
    for point in points:
        if point["median_runtime_s"] is not None:
            groups[point["algorithm"], point["config_id"]].append(point)
    labels = _labels(sorted(groups))
    slopes = {(fit["algorithm"], fit["config_id"]): fit for fit in fits}
    if not groups:
        _empty(axis, "No validated Berlin runs. Supply a Berlin result CSV with --scaling-csv.")
    else:
        sizes = set()
        for key, series in sorted(groups.items()):
            color = colors[key]
            x = [point["side_cells"] for point in series]
            y = [point["median_runtime_s"] for point in series]
            sizes.update(x)
            fit = slopes[key]
            label = labels[key]
            if fit["slope"] is not None:
                label += f" (slope {fit['slope']:.2f})"
                fitted = np.exp(fit["log_intercept"] + fit["slope"] * np.log(x))
                axis.loglog(x, fitted, color=color, linestyle="--", linewidth=1.4)
            axis.loglog(x, y, marker="o", linestyle="none", color=color, label=label)
        axis.set_xticks(sorted(sizes), [str(size) for size in sorted(sizes)])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.yaxis.set_minor_locator(NullLocator())
        _decorate(axis, "Median successful runtime (s)", "Map side length (cells)")
        _legend(axis)
    return _save(figure, directory / "scaling.png", note)


def generate_all_plots(
    results_csv: str | Path,
    output_dir: str | Path,
    *,
    scaling_csv: str | Path | None = None,
    memory_csv: str | Path | None = None,
    code_id: str | None = None,
    figure_note: str | None = None,
) -> list[Path]:
    """Write tables and figures for one selected code revision."""
    directory = Path(output_dir)
    trials = read_trials(results_csv, code_id=code_id)
    memory = read_trials(memory_csv, code_id=code_id) if memory_csv else []
    scaling = read_trials(scaling_csv, code_id=code_id) if scaling_csv else trials
    sources = [source for source in (results_csv, memory_csv, scaling_csv) if source]
    paths, summary, cases = write_report(directory, trials, memory, sources=sources)
    families = sorted({row["family"] for row in summary})
    keys = sorted({(row["algorithm"], row["config_id"]) for row in summary})
    labels = _labels(keys)
    cost = cost_time_rows(trials)
    scaling_points, fits = scaling_rows(scaling)
    scaling_keys = sorted({(row["algorithm"], row["config_id"]) for row in scaling_points} - set(keys))
    colors = {key: COLORS[index % len(COLORS)] for index, key in enumerate([*keys, *scaling_keys])}
    paths.extend([
        write_table(directory / "cost_time.csv", COST_COLUMNS, cost),
        write_table(directory / "scaling_points.csv", SCALING_COLUMNS, scaling_points),
        write_table(directory / "scaling_fit.csv", FIT_COLUMNS, fits),
        _family_boxplot(cases, families, labels, colors, directory, figure_note),
        _gap_by_map(cases, labels, colors, directory, figure_note),
        _success_plot(summary, families, labels, colors, directory, figure_note),
        _cost_plot(cost, families, labels, colors, directory, figure_note),
        _scaling_plot(scaling_points, fits, colors, directory, figure_note),
    ])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--scaling-csv", type=Path)
    parser.add_argument("--memory-csv", type=Path)
    parser.add_argument("--code-id")
    parser.add_argument("--figure-note", help="Short dataset note displayed below figure titles")
    args = parser.parse_args()
    paths = generate_all_plots(args.results_csv, args.output_dir, scaling_csv=args.scaling_csv,
                               memory_csv=args.memory_csv, code_id=args.code_id, figure_note=args.figure_note)
    print(f"Wrote {len(paths)} tables, metadata files, and figures.")


if __name__ == "__main__":
    main()
