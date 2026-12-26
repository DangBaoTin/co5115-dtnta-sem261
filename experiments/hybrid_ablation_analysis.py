"""Analyze the hybrid ablation run: tables, paired tests and figures for the report.

The ablation runs plain ACO and every on/off combination of the three components
(H: wall-aware hint, S: pheromone seeding, R: A* repair) on the same cases and seeds.
Two extra variants seed the pheromone without any contrast between the seed path and
the other moves ("flat"), which shows whether the seed works through the pheromone.

The script prints LaTeX tables to the terminal and writes two figures. The tables are
pasted into the report section.

Usage:
    uv run python -m experiments.hybrid_ablation_analysis results/hybrid_ablation.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.stats import (
    Trial,
    astar_baselines,
    compare_paired_wilcoxon,
    optimality_gap,
    read_trials,
    summarize_distribution,
)

PLAIN = "Plain ACO"
GROUPS = ("short", "medium", "long")
FLAGS = (
    ("H", "use_wall_aware_hint"),
    ("S", "use_pheromone_seeding"),
    ("R", "use_astar_repair"),
)
ORDER = (
    PLAIN, "H", "S", "R", "H+S", "H+R", "S+R", "H+S+R", "S flat", "S+R flat",
)
# Pairs of variants (a, b) whose paired difference in gap is tested.
CONTRASTS = (
    ("S+R", "S"),
    ("H+S+R", "S+R"),
    ("H+S", "S"),
    ("S", PLAIN),
    ("H", PLAIN),
    ("R", PLAIN),
    ("S", "S flat"),
    ("S+R", "S+R flat"),
)
OPTIMAL_TOLERANCE = 1e-6
COLORS = {
    PLAIN: "#526629", "H": "#995661", "S": "#c55a11", "R": "#753d9a",
    "H+S": "#e0902f", "H+R": "#b07fc4", "S+R": "#2563a6", "H+S+R": "#138168",
    "S flat": "#a0a0a0", "S+R flat": "#707070",
}


def variant_label(algorithm: str, params: dict) -> str:
    """Name a configuration by the components it switches on."""
    if algorithm == "aco":
        return PLAIN
    on = "+".join(letter for letter, flag in FLAGS if params.get(flag))
    if not on:
        return "all off"
    return on + (" flat" if params.get("seed_baseline") == 1.0 else "")


def read_variants(results_csv: Path) -> dict[str, str]:
    """Map each config id in the run to its variant name."""
    folder = results_csv.parent / f"{results_csv.name}.configs"
    labels = {}
    for path in sorted(folder.glob("*.json")):
        if path.name.endswith(".suite.json"):
            continue
        config = json.loads(path.read_text(encoding="utf-8"))
        labels[path.stem] = variant_label(config["algorithm"], config.get("params", {}))
    return labels


def read_groups(results_csv: Path) -> dict[str, str]:
    """Map each run id to its case group (short, medium or long)."""
    with results_csv.open(newline="", encoding="utf-8-sig") as stream:
        return {row["run_id"]: row["case_group"] for row in csv.DictReader(stream)}


class Ablation:
    """The trials of one ablation run with their variant, group and gap."""

    def __init__(self, results_csv: Path) -> None:
        results_csv = Path(results_csv)
        labels = read_variants(results_csv)
        groups = read_groups(results_csv)
        trials = read_trials(results_csv)
        self.baselines = astar_baselines(trials)
        self.rows = []
        for trial in trials:
            if trial.algorithm == "astar" or trial.repetition != 0:
                continue
            if trial.measurement != "timing":
                continue
            self.rows.append(
                {
                    "trial": trial,
                    "variant": labels[trial.config_id],
                    "group": groups[trial.run_id],
                    "gap": optimality_gap(trial, self.baselines),
                    "key": (trial.map_name, trial.case_id, trial.seed),
                }
            )

    def select(self, variant: str, group: str | None = None) -> list[dict]:
        return [
            r
            for r in self.rows
            if r["variant"] == variant and (group is None or r["group"] == group)
        ]


def summarize(ablation: Ablation) -> list[dict]:
    """Solved runs, mean gap with its 95% interval, and optimal runs per variant."""
    rows = []
    for variant in ORDER:
        for group in GROUPS:
            runs = ablation.select(variant, group)
            gaps = [r["gap"] for r in runs if r["gap"] is not None]
            spread = summarize_distribution(gaps)
            margin = (
                None
                if spread["ci95_high"] is None
                else spread["ci95_high"] - spread["mean"]
            )
            rows.append(
                {
                    "variant": variant,
                    "group": group,
                    "runs": len(runs),
                    "solved": len(gaps),
                    "gap_mean": mean(gaps) if gaps else None,
                    "gap_margin": margin,
                    "optimal": sum(g <= OPTIMAL_TOLERANCE for g in gaps),
                }
            )
    return rows


def history(trial: Trial) -> list[tuple[float, float]]:
    """The (time, length) points of a run, sorted by time."""
    if trial.history is None:
        return []
    raw = json.loads(trial.history.read_text(encoding="utf-8"))
    return sorted((float(t), float(length)) for t, length in raw)


def preparation_effect(ablation: Ablation, group: str) -> list[dict]:
    """For variants with seeding, compare the first path of a run with the final one.

    With seeding on, the first history point is the seed after polishing, the path
    that ACO starts from. The rows give the mean gap of that path, the mean final
    gap, and the number of runs in which ACO found a shorter path than the seed.
    """
    baselines = ablation.baselines
    rows = []
    for variant in (v for v in ORDER if "S" in v.split()[0].split("+")):
        start_gaps, final_gaps, improved = [], [], 0
        for run in ablation.select(variant, group):
            points = history(run["trial"])
            baseline = baselines.get(run["trial"].case_key)
            if not points or not baseline:
                continue
            first, last = points[0][1], points[-1][1]
            start_gaps.append(100 * (first - baseline) / baseline)
            final_gaps.append(100 * (last - baseline) / baseline)
            improved += last < first - 1e-9
        if start_gaps:
            rows.append(
                {
                    "variant": variant,
                    "group": group,
                    "runs": len(start_gaps),
                    "start_gap": mean(start_gaps),
                    "final_gap": mean(final_gaps),
                    "improved": improved,
                }
            )
    return rows


def contrast_rows(ablation: Ablation) -> list[dict]:
    """Paired Wilcoxon tests on the gaps of matched runs, with Holm correction.

    Runs are matched by map, case and seed, and only pairs in which both variants
    found a path are used.
    """
    rows = []
    for a, b in CONTRASTS:
        for group in GROUPS:
            x = {r["key"]: r["gap"] for r in ablation.select(a, group)}
            y = {r["key"]: r["gap"] for r in ablation.select(b, group)}
            shared = sorted(
                k for k in x.keys() & y.keys() if x[k] is not None and y[k] is not None
            )
            if not shared:
                continue
            test = compare_paired_wilcoxon(
                [x[k] for k in shared], [y[k] for k in shared]
            )
            rows.append({"a": a, "b": b, "group": group, **test})
    ranked = sorted(
        (r for r in rows if r["pvalue"] is not None), key=lambda r: r["pvalue"]
    )
    previous = 0.0
    for index, row in enumerate(ranked):
        previous = min(1.0, max(previous, (len(ranked) - index) * row["pvalue"]))
        row["pvalue_holm"] = previous
    return rows


def all_off_mismatches(ablation: Ablation) -> int:
    """Count runs where the all-off hybrid differs from plain ACO.

    Only runs that stopped on the evaluation limit are compared, because the other
    runs depend on the clock.
    """
    plain = {r["key"]: r for r in ablation.select(PLAIN)}
    count = 0
    for run in ablation.select("all off"):
        other = plain.get(run["key"])
        if other is None:
            continue
        both = run["trial"].evaluations, other["trial"].evaluations
        limited = all(
            r["trial"].evaluations is not None and r["trial"].evaluations >= 10_000
            for r in (run, other)
        )
        if limited and run["gap"] != other["gap"] and both[0] == both[1]:
            count += 1
    return count


def sample_time_curves(
    ablation: Ablation, group: str, horizon: float = 5.0, step: float = 0.05
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Median gap over time per variant, among all runs of the group.

    A run counts as unsolved (infinite gap) until its first path appears, so the
    median is finite only once more than half of the runs have a path.
    """
    baselines = ablation.baselines
    clock = np.arange(0.0, horizon + step / 2, step)
    curves = {}
    for variant in ORDER:
        runs = ablation.select(variant, group)
        table = []
        for run in runs:
            baseline = baselines.get(run["trial"].case_key)
            points = history(run["trial"])
            values = []
            for t in clock:
                best = [length for time, length in points if time <= t]
                values.append(
                    100 * (min(best) - baseline) / baseline if best else math.inf
                )
            table.append(values)
        if table:
            curves[variant] = (clock, np.median(np.array(table), axis=0))
    return curves


def plot_gap_boxes(ablation: Ablation, path: Path) -> None:
    """Box plot of the gap of solved runs, one panel per case group."""
    figure, axes = plt.subplots(
        1, 3, figsize=(11, 3.8), sharey=True, layout="constrained"
    )
    for axis, group in zip(axes, GROUPS):
        data, names, positions = [], [], []
        for variant in ORDER:
            runs = ablation.select(variant, group)
            gaps = [r["gap"] for r in runs if r["gap"] is not None]
            if gaps:
                data.append(gaps)
                names.append(variant)
        axis.boxplot(data, showfliers=True, flierprops={"markersize": 2})
        axis.set_xticks(range(1, len(names) + 1), names, rotation=60, ha="right")
        missing = [v for v in ORDER if v not in names]
        if missing:
            axis.text(
                0.5, 0.95, "no path found:\n" + ", ".join(missing),
                transform=axis.transAxes, ha="center", va="top", fontsize=8,
            )
        axis.set_title(f"{group} cases")
        axis.grid(axis="y", color="#d9dfe7", linewidth=0.7)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Gap to the optimum (%)")
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_time_curves(ablation: Ablation, path: Path) -> None:
    """Median gap over time for the medium and long cases."""
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 3.8), sharey=True, layout="constrained"
    )
    for axis, group in zip(axes, ("medium", "long")):
        for variant, (clock, curve) in sample_time_curves(ablation, group).items():
            finite = np.isfinite(curve)
            if finite.any():
                axis.step(
                    clock[finite], curve[finite], where="post",
                    color=COLORS[variant], label=variant, linewidth=1.6,
                    linestyle="--" if variant.endswith("flat") else "-",
                )
        axis.set_title(f"{group} cases")
        axis.set_xlabel("Time (s)")
        axis.grid(color="#d9dfe7", linewidth=0.7)
    axes[0].set_ylabel("Median gap (%)")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


SUMMARY_CAPTION = (
    "Ablation results. For each variant and group of cases (90 runs each), the number "
    "of runs that found a path (solved) and the mean gap to the optimum over those "
    "runs, with the half-width of its 95\\% confidence interval. H is the wall-aware "
    "hint, S pheromone seeding and R A* repair; flat means the seed gives no "
    "pheromone contrast."
)
PREPARATION_CAPTION = (
    "Gap of the path that ACO starts from (the seed, polished when R is on) and of "
    "the final path, and the number of runs in which ACO found a shorter path than "
    "its start. Mean over the 90 runs of each group."
)
TESTS_CAPTION = (
    "Paired comparisons of the gap between two variants on matched runs where both "
    "found a path (Wilcoxon test, Holm-corrected p-values)."
)


def _longtable(spec: str, caption: str, label: str, heading: str, body: str) -> str:
    return (
        f"\\begin{{longtable}}{{{spec}}}\n"
        f"    \\caption{{{caption}}}\\label{{{label}}} \\\\\n"
        f"{heading}    \\endfirsthead\n"
        f"{heading}    \\endhead\n"
        "    \\bottomrule\n    \\endlastfoot\n"
        f"{body}\\end{{longtable}}\n"
    )


def _fmt(value: float | None, digits: int = 2) -> str:
    """Format a number for a table cell, with a true minus sign in math mode."""
    if value is None:
        return "--"
    text = f"{value:.{digits}f}"
    return f"${text}$" if text.startswith("-") else text


def _gap_cell(row: dict) -> str:
    """Format a mean gap with the half-width of its 95% confidence interval."""
    if row["gap_mean"] is None:
        return "--"
    if row["gap_margin"] is None:
        return _fmt(row["gap_mean"])
    return f"{_fmt(row['gap_mean'])} $\\pm$ {_fmt(row['gap_margin'])}"


def _table(spec: str, caption: str, label: str, heading: str, body: str) -> str:
    """A table that stays on one page, for the short summary table."""
    return (
        "\\begin{table}[!t]\n    \\centering\n"
        f"    \\caption{{{caption}}}\\label{{{label}}}\n"
        "    \\tablefont\n    \\setlength{\\tabcolsep}{8pt}\n"
        f"    \\begin{{tabular}}{{{spec}}}\n{heading}{body}"
        "    \\bottomrule\n    \\end{tabular}\n\\end{table}\n"
    )


def render_summary(rows: list[dict]) -> str:
    """Render the per-variant results as a LaTeX longtable."""
    heading = (
        "    \\toprule\n"
        "    & \\multicolumn{2}{c}{Short} & \\multicolumn{2}{c}{Medium} & "
        "\\multicolumn{2}{c}{Long} \\\\\n"
        "    \\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}\n"
        "    Variant & Solved & Gap (\\%) & Solved & Gap (\\%) & "
        "Solved & Gap (\\%) \\\\\n"
        "    \\midrule\n"
    )
    body = ""
    for variant in ORDER:
        cells = []
        for group in GROUPS:
            row = next(
                r for r in rows if r["variant"] == variant and r["group"] == group
            )
            cells += [str(row["solved"]), _gap_cell(row)]
        body += f"    {variant} & " + " & ".join(cells) + " \\\\\n"
    return _table("lcccccc", SUMMARY_CAPTION, "tab:ablation-summary", heading, body)


def render_preparation(rows: list[dict]) -> str:
    """Render the start-versus-final comparison as a LaTeX longtable."""
    heading = (
        "    \\toprule\n"
        "    & \\multicolumn{3}{c}{Short} & \\multicolumn{3}{c}{Medium} & "
        "\\multicolumn{3}{c}{Long} \\\\\n"
        "    \\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}\n"
        "    Variant & Start & Final & Improved & Start & Final & Improved & "
        "Start & Final & Improved \\\\\n"
        "    \\midrule\n"
    )
    variants = [v for v in ORDER if any(r["variant"] == v for r in rows)]
    body = ""
    for variant in variants:
        cells = []
        for group in GROUPS:
            row = next(
                (r for r in rows if r["variant"] == variant and r["group"] == group),
                None,
            )
            if row is None:
                cells += ["--", "--", "--"]
            else:
                cells += [
                    _fmt(row["start_gap"]),
                    _fmt(row["final_gap"]),
                    str(row["improved"]),
                ]
        body += f"    {variant} & " + " & ".join(cells) + " \\\\\n"
    label = "tab:ablation-start"
    return _longtable("lrrrrrrrrr", PREPARATION_CAPTION, label, heading, body)


def _p_text(p: float | None) -> str:
    if p is None:
        return "--"
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def render_tests(rows: list[dict]) -> str:
    """Render the paired tests as a LaTeX longtable."""
    heading = (
        "    \\toprule\n"
        "    Comparison & Cases & Pairs & Different & Median difference & "
        "p (Holm) \\\\\n"
        "    \\midrule\n"
    )
    body = ""
    for row in rows:
        p = row.get("pvalue_holm")
        body += (
            f"    {row['a']} vs {row['b']} & {row['group']} & {row['n_pairs']} & "
            f"{row['n_nonzero']} & {_fmt(row['median_difference'], 3)} & "
            f"{_p_text(p)} \\\\\n"
        )
    return _longtable("llrrrr", TESTS_CAPTION, "tab:ablation-tests", heading, body)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("--figures", type=Path, default=Path("report/figures"))
    args = parser.parse_args(argv)

    ablation = Ablation(args.results_csv)
    mismatches = all_off_mismatches(ablation)
    print(f"% runs where all-off differs from plain ACO: {mismatches}")
    print(render_summary(summarize(ablation)))
    preparation = []
    for group in GROUPS:
        preparation += preparation_effect(ablation, group)
    print(render_preparation(preparation))
    print(render_tests(contrast_rows(ablation)))
    args.figures.mkdir(parents=True, exist_ok=True)
    plot_gap_boxes(ablation, args.figures / "hybrid_ablation_gap.pdf")
    plot_time_curves(ablation, args.figures / "hybrid_ablation_time.pdf")


if __name__ == "__main__":
    main()
