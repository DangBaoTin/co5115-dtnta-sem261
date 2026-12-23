"""Summarize the hybrid tuning run as one table for the report.

The tuning run changes one setting of a base configuration at a time. This script
reads the runner CSV, labels each configuration by the settings that differ from the
base, and prints a LaTeX table with the number of solved runs, the mean optimality
gap and the mean number of expanded nodes. The table is pasted into the report
section. With --csv, the same numbers are also written as a CSV file.

Usage:
    uv run python -m experiments.hybrid_tuning_summary results/hybrid_tuning.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from experiments.stats import Trial, astar_baselines, optimality_gap, read_trials

# The runner stores only the parameters a configuration passes explicitly. These are
# the values the solver used for everything else when the tuning run was made.
BASE_SETTINGS = {
    "repair_max_span": 30,
    "polish_rounds": 100,
    "repair_attempts": 3,
    "seed_weight": 2.0,
    "seed_baseline": None,
    "tau_min": None,
}
# Settings in the order of the table blocks: name, row title, symbol in the report.
BLOCKS = (
    ("repair_max_span", "Repair span $M$", "M"),
    ("polish_rounds", "Polishing calls $R$", "R"),
    ("repair_attempts", "Tries per call $K$", "K"),
    ("seed_weight", "Seed weight $w$", "w"),
    ("seed_baseline", "Off-path pheromone $\\tau_0$", "\\tau_0"),
    ("tau_min", "Minimum pheromone $\\tau_{\\min}$", "\\tau_{\\min}"),
)
SYMBOLS = {name: symbol for name, _, symbol in BLOCKS}
# The report shows the pheromone settings by value. The off-path level has no value of
# its own in the base, it follows the minimum pheromone, which is 0.01.
BASE_DISPLAY = {"seed_baseline": 0.01, "tau_min": 0.01}
# The value of every tuned setting in our final configuration.
FINAL = {
    "repair_max_span": 120,
    "polish_rounds": 100,
    "repair_attempts": 3,
    "seed_weight": 2.0,
    "seed_baseline": 0.01,
    "tau_min": 0.01,
}
BASE_LABEL = "base"
COMBINED_LABEL = "combined"
PLAIN_LABEL = "plain ACO"
OPTIMAL_TOLERANCE = 1e-6
# With seed weight 1 the seed is the optimal A* path, so the hybrid just returns A*'s
# answer. The table leaves this setting out.
MIN_SEED_WEIGHT = 1.0
LABEL = "tab:hybrid-tuning"
CAPTION = (
    "Tuning results, 100 runs per row. Each block changes one setting of the base "
    "configuration. The star marks the value in our final configuration. Nodes are "
    "in thousands. Plain ACO's gap is left out, because it covers only the 49 runs it "
    "solved. ACO itself expands no nodes."
)


def read_configs(results_csv: Path) -> dict[str, dict]:
    """Read the parameters of every configuration the runner saved."""
    folder = results_csv.parent / f"{results_csv.name}.configs"
    configs = {}
    for path in sorted(folder.glob("*.json")):
        if path.name.endswith(".suite.json"):
            continue
        configs[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return configs


def changed_settings(params: dict) -> dict:
    """Return the tuned settings that differ from the base configuration."""
    return {
        name: params[name]
        for name, base in BASE_SETTINGS.items()
        if name in params and params[name] != base
    }


def summarize(trials: Sequence[Trial], configs: dict[str, dict]) -> list[dict]:
    """Summarize each configuration over all of its runs.

    Args:
        trials: Runner rows from one tuning CSV.
        configs: Parameters of each configuration, keyed by config id.

    Returns:
        One row per configuration with its label, the settings it changes, the
        number of runs and solved runs, the mean gap (percent) and the mean number
        of expanded nodes over the solved runs, and how many solved runs are optimal.
    """
    baselines = astar_baselines(trials)
    runs = defaultdict(list)
    for trial in trials:
        if trial.algorithm != "astar":
            runs[trial.config_id].append(trial)

    rows = []
    for config_id, group in runs.items():
        algorithm = group[0].algorithm
        changes = changed_settings(configs[config_id].get("params", {}))
        if algorithm == "aco":
            label = PLAIN_LABEL
        elif not changes:
            label = BASE_LABEL
        elif len(changes) == 1:
            label = next(iter(changes))
        else:
            label = COMBINED_LABEL
        solved = [t for t in group if t.valid_length is not None]
        gaps = [optimality_gap(t, baselines) for t in solved]
        gaps = [g for g in gaps if g is not None]
        nodes = [t.nodes_expanded for t in solved if t.nodes_expanded is not None]
        rows.append(
            {
                "label": label,
                "changes": changes,
                "runs": len(group),
                "solved": len(solved),
                "gap_mean": sum(gaps) / len(gaps) if gaps else None,
                "optimal": sum(g <= OPTIMAL_TOLERANCE for g in gaps),
                "nodes_mean": sum(nodes) / len(nodes) if nodes else None,
            }
        )
    return rows


def _block_rows(rows: list[dict], name: str) -> list[tuple[object, dict]]:
    """Rows of one block as (value, row) pairs sorted by value, base included."""
    base = next(r for r in rows if r["label"] == BASE_LABEL)
    base_value = BASE_DISPLAY.get(name, BASE_SETTINGS[name])
    block = [(base_value, base)]
    block += [(r["changes"][name], r) for r in rows if r["label"] == name]
    if name == "seed_weight":
        block = [item for item in block if item[0] > MIN_SEED_WEIGHT]
    return sorted(block, key=lambda item: item[0])


def write_csv(rows: list[dict], path: Path) -> None:
    """Write the summary rows as a CSV file."""
    fields = ("label", "changes", "runs", "solved", "gap_mean", "optimal", "nodes_mean")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "changes": json.dumps(row["changes"])})


def render_latex(rows: list[dict]) -> str:
    """Render the summary as a LaTeX longtable, so it can break across pages."""

    def line(setting: str, row: dict, mark: str = "") -> str:
        # Plain ACO's gap covers only its easy solved runs, so it is not comparable.
        no_gap = row["gap_mean"] is None or row["label"] == PLAIN_LABEL
        gap = "--" if no_gap else f"{row['gap_mean']:.2f}"
        nodes = "--" if row["nodes_mean"] is None else f"{row['nodes_mean'] / 1000:.0f}"
        return (
            f"    {setting}{mark} & {row['solved']}/{row['runs']} & {gap} & "
            f"{row['optimal']} & {nodes} \\\\"
        )

    out = []
    plain = next((r for r in rows if r["label"] == PLAIN_LABEL), None)
    if plain is not None:
        out.append(line("Plain ACO", plain))
        out.append("    \\midrule")
    first = True
    for name, title, _ in BLOCKS:
        if not any(r["label"] == name for r in rows):
            continue
        if not first:
            out.append("    \\midrule")
        first = False
        for value, row in _block_rows(rows, name):
            setting = f"{title} \\(= {value:g}\\)"
            if row["label"] == BASE_LABEL:
                setting += " (base)"
            mark = " $\\star$" if FINAL[name] == value else ""
            out.append(line(setting, row, mark))
    combined = [r for r in rows if r["label"] == COMBINED_LABEL]
    if combined:
        out.append("    \\midrule")
        for row in combined:
            parts = ", ".join(
                f"\\({SYMBOLS[k]} = {v:g}\\)" for k, v in row["changes"].items()
            )
            out.append(line("Combined: " + parts, row))
    heading = (
        "    \\toprule\n"
        "    Setting & Solved & Mean gap (\\%) & Optimal runs & "
        "Nodes (k) \\\\\n"
        "    \\midrule\n"
    )
    start = (
        "\\begin{longtable}{lrrrr}\n"
        f"    \\caption{{{CAPTION}}}\\label{{{LABEL}}} \\\\\n"
        + heading
        + "    \\endfirsthead\n"
        + heading
        + "    \\endhead\n"
        "    \\bottomrule\n    \\endlastfoot\n"
    )
    return start + "\n".join(out) + "\n\\end{longtable}\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("--csv", type=Path, help="also write the summary as a CSV")
    args = parser.parse_args(argv)

    trials = read_trials(args.results_csv)
    rows = summarize(trials, read_configs(args.results_csv))
    if args.csv is not None:
        write_csv(rows, args.csv)
    print(render_latex(rows), end="")


if __name__ == "__main__":
    main()
