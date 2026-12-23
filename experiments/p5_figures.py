"""Render the three paired figures for the Experiments section from runner CSVs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from experiments.plots import _run_history, scaling_rows
from experiments.stats import astar_baselines, build_tables, read_trials

OUTPUT = Path(__file__).resolve().parents[1] / "report/assets/p5"
SOLVERS = {
    "astar": ("A*", "#245c98", "o"),
    "jps": ("JPS", "#178477", "s"),
    "theta_star": ("Theta*", "#734baa", "^"),
    "aco": ("ACO", "#cc5b18", "o"),
    "hybrid_aco_astar": ("Hybrid", "#982f56", "x"),
}


def panels(height=2.3):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, height), layout="constrained")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dee4ea", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)
    return fig, axes


def save(fig, name):
    fig.savefig(OUTPUT / name, metadata={"CreationDate": None})
    plt.close(fig)


def outcomes(cases, histories):
    fig, (length, success) = panels()
    for offset, family, color in [(-0.18, "random", "#245c98"), (0.18, "rooms", "#d98a2f")]:
        samples = [[r["length_median"] for r in cases if r["algorithm"] == key
                    and r["family"] == family and r["length_median"] is not None]
                   for key in SOLVERS]
        boxes = length.boxplot(samples, positions=np.arange(5) + offset, widths=0.31,
                               patch_artist=True, manage_ticks=False,
                               boxprops={"facecolor": color, "alpha": 0.65},
                               medianprops={"color": "#131e29", "linewidth": 1.5})
        boxes["boxes"][0].set_label(family.title())
    length.set_xticks(range(5), [v[0] for v in SOLVERS.values()])
    length.set(ylabel="Path length (cell units)", ylim=(-6, 525))
    length.legend(ncols=2, loc="upper center")

    for key, (name, color, marker) in SOLVERS.items():
        runs = histories[key]
        times = np.sort([ts[0] for ts, _ in runs if ts])
        clock = np.geomspace(0.0001, 5, 220)
        rates = np.searchsorted(times, clock, side="right") * 100 / len(runs)
        success.semilogx(clock, rates, label=name, color=color, marker=marker, markevery=25)
    success.set(ylim=(-3, 105), ylabel="Attempts with a path (%)", xlabel="Solver time (s)")
    success.set_xticks([0.0001, 0.001, 0.01, 0.1, 1, 5], ["0.0001", "0.001", "0.01", "0.1", "1", "5"])
    success.legend(loc="upper left", handlelength=1.3, labelspacing=0.25)
    save(fig, "outcomes.pdf")


def terrain(cases):
    fig, axes = panels(2.05)
    for ax, sizes, pattern, label in [
        (axes[0], [10, 20, 30], "random512-{}-", "Random wall density (%)"),
        (axes[1], [8, 16, 32, 64], "{}room_", "Rooms side length (cells)"),
    ]:
        ax.axhline(0, color="#697584", linewidth=0.8)
        for key, offset in [("theta_star", -0.14), ("hybrid_aco_astar", 0.14)]:
            name, color, marker = SOLVERS[key]
            for i, size in enumerate(sizes):
                gaps = [r["gap_pct_median"] for r in cases if r["algorithm"] == key
                        and r["map_name"].startswith(pattern.format(size))
                        and r["gap_pct_median"] is not None]
                x = i + offset
                ax.scatter(x + np.linspace(-0.09, 0.09, len(gaps)), gaps, marker=marker,
                           color=color, s=13, alpha=0.72, label=name if i == 0 else None)
                ax.hlines(np.median(gaps), x - 0.12, x + 0.12, color="black", lw=1.5)
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set(xlabel=label, ylim=(-8.6, 9.7), yticks=[-8, -4, 0, 4, 8])
    axes[0].set_ylabel("Gap to grid A* (%)")
    axes[0].legend(loc="upper left", labelspacing=0.2)
    save(fig, "terrain.pdf")


def timing(histories, scaling):
    fig, (cost, berlin) = panels(2.48)
    # Use the incumbent of each run at t. A run only enters the mean once it has a path.
    clock = np.geomspace(0.01, 5, 250)
    for key in ["aco", "hybrid_aco_astar"]:
        name, color, marker = SOLVERS[key]
        total, count = np.zeros_like(clock), np.zeros_like(clock)
        for times, ratios in histories[key]:
            index = np.searchsorted(times, clock, side="right") - 1
            seen = index >= 0
            total[seen] += np.asarray(ratios)[index[seen]] - 100
            count[seen] += 1
        seen = count > 0
        cost.semilogx(clock[seen], total[seen] / count[seen], marker=marker,
                      color=color, label=name, markevery=15)
    cost.set_xticks([0.01, 0.05, 0.2, 1, 5], ["0.01", "0.05", "0.2", "1", "5"])
    cost.set(xlabel="Solver time (s)", ylabel="Mean best gap to A* (%)")

    points, fits = scaling_rows(scaling)
    for fit in sorted(fits, key=lambda r: list(SOLVERS).index(r["algorithm"])):
        key = fit["algorithm"]
        name, color, marker = SOLVERS[key]
        series = [p for p in points if p["algorithm"] == key and p["median_runtime_s"] is not None]
        x = np.array([p["side_cells"] for p in series])
        y = [p["median_runtime_s"] for p in series]
        fitted = np.exp(fit["log_intercept"] + fit["slope"] * np.log(x))
        berlin.loglog(x, fitted, "--", color=color, lw=1)
        berlin.loglog(x, y, marker, color=color, label=name, ms=5, fillstyle="none")
    berlin.set_xticks([256, 512, 1024], ["256", "512", "1024"])
    berlin.xaxis.set_minor_locator(NullLocator())
    berlin.set(xlabel="Berlin map side (cells)", ylabel="Successful runtime (s)", ylim=(0.0015, 9))
    handles, labels = berlin.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, handlelength=1)
    save(fig, "timing.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_csv", type=Path)
    parser.add_argument("scaling_csv", type=Path)
    args = parser.parse_args()
    main_runs = read_trials(args.report_csv)
    scaling = read_trials(args.scaling_csv)
    if len({t.code_id for t in main_runs + scaling}) != 1:
        parser.error("Use both timing CSVs from the same code revision.")
    for group in (main_runs, scaling):
        if (len({t.solver_key for t in group}) != len(SOLVERS)
                or {t.algorithm for t in group} != set(SOLVERS)
                or any(t.measurement != "timing" for t in group)):
            parser.error("Expected one timing configuration for each of the five solvers.")
    _, cases, _ = build_tables(main_runs)
    baseline = astar_baselines(main_runs)
    histories = {key: [] for key in SOLVERS}
    for trial in main_runs:
        if trial.repetition == 0:
            histories[trial.algorithm].append(_run_history(trial, baseline[trial.case_key]))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with plt.rc_context({"font.size": 8.5, "legend.fontsize": 8, "legend.frameon": False,
                         "lines.markersize": 3.4, "pdf.fonttype": 42}):
        outcomes(cases, histories)
        terrain(cases)
        timing(histories, scaling)


if __name__ == "__main__":
    main()
