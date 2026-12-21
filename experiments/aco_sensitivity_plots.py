"""Generate ACO hyperparameter sensitivity & beta=0 ablation plots/tables (Owner: P3).

Reads CSVs produced by ``experiments.run`` on the MovingAI tuning set:
    python -m experiments.aco_sensitivity_plots \\
        --tuning-csv results/aco_tuning.csv \\
        --ablation-csv results/aco_ablation_beta0.csv \\
        --out-dir results/aco-analysis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load_params_by_config(csv_path: Path, df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    cfg_dir = csv_path.parent / f"{csv_path.name}.configs"
    mapping: dict[str, dict[str, Any]] = {}
    for cid in df["config_id"].unique():
        cfg = json.loads((cfg_dir / f"{cid}.json").read_text(encoding="utf-8"))
        mapping[cid] = {
            "algorithm": cfg["algorithm"],
            **cfg.get("params", {}),
        }
    return mapping


def _summarize_tuning(df: pd.DataFrame, params_map: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (cid, grp), sub in df.groupby(["config_id", "case_group"], sort=False):
        meta = params_map[cid]
        ok = sub[sub["status"] == "ok"]
        n = len(sub)
        n_ok = len(ok)
        rows.append(
            {
                "config_id": cid,
                "algorithm": meta["algorithm"],
                "alpha": meta.get("alpha"),
                "beta": meta.get("beta"),
                "rho": meta.get("rho"),
                "num_ants": meta.get("num_ants"),
                "case_group": grp,
                "n": n,
                "n_ok": n_ok,
                "success_rate_pct": (n_ok / n * 100.0) if n else 0.0,
                "median_gap_pct": float(ok["gap"].median()) if n_ok else np.nan,
                "q1_gap_pct": float(ok["gap"].quantile(0.25)) if n_ok else np.nan,
                "q3_gap_pct": float(ok["gap"].quantile(0.75)) if n_ok else np.nan,
                "median_runtime_s": float(sub["runtime"].median()) if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _plot_sensitivity(summary: pd.DataFrame, out_path: Path, case_group: str = "near") -> None:
    aco = summary[(summary["algorithm"] == "aco") & (summary["case_group"] == case_group)]
    if aco.empty:
        return

    # Baseline values around which OFAT sweeps were conducted.
    base = {"alpha": 1.0, "beta": 2.0, "rho": 0.1, "num_ants": 20}
    sweeps = [
        ("alpha", r"Pheromone weight $\alpha$"),
        ("beta", r"Heuristic weight $\beta$"),
        ("rho", r"Evaporation rate $\rho$"),
        ("num_ants", r"Colony size $m$"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (param, xlabel) in zip(axes.flat, sweeps):
        mask = np.ones(len(aco), dtype=bool)
        for other, val in base.items():
            if other != param:
                mask &= aco[other] == val
        sub = aco[mask].sort_values(param)
        if sub.empty:
            continue

        x = sub[param].to_numpy(dtype=float)
        med = sub["median_gap_pct"].to_numpy(dtype=float)
        yerr_low = np.maximum(0.0, med - sub["q1_gap_pct"].to_numpy(dtype=float))
        yerr_high = np.maximum(0.0, sub["q3_gap_pct"].to_numpy(dtype=float) - med)
        succ = sub["success_rate_pct"].to_numpy(dtype=float)

        color_gap = "#1f77b4"
        color_succ = "#d62728"

        ax.errorbar(
            x,
            med,
            yerr=[yerr_low, yerr_high],
            marker="o",
            linewidth=2.0,
            capsize=4,
            color=color_gap,
            label="Median gap % (IQR)",
        )
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Optimality gap vs. A* (%)", color=color_gap, fontsize=9)
        ax.tick_params(axis="y", labelcolor=color_gap)
        ax.grid(True, linestyle="--", alpha=0.35)

        ax2 = ax.twinx()
        ax2.plot(
            x,
            succ,
            marker="s",
            linestyle="--",
            linewidth=1.8,
            color=color_succ,
            label="Success rate %",
        )
        ax2.set_ylabel("Success rate (%)", color=color_succ, fontsize=9)
        ax2.tick_params(axis="y", labelcolor=color_succ)
        ax2.set_ylim(0, 105)

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)

    fig.suptitle(
        f"ACO Parameter Sensitivity on MovingAI Tuning Set (case_group='{case_group}')",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _analyze_ablation(
    csv_path: Path,
    out_dir: Path,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    params_map = _load_params_by_config(csv_path, df)
    df["beta"] = df["config_id"].map(lambda cid: params_map[cid].get("beta"))

    aco_df = df[df["algorithm"] == "aco"].copy()
    betas = sorted(b for b in aco_df["beta"].dropna().unique())
    if 0.0 not in betas or len(betas) < 2:
        raise ValueError(f"Expected beta=0.0 and at least one beta>0 in {csv_path}, got {betas}")

    tuned_beta = max(b for b in betas if b > 0.0)
    stat_rows: list[dict[str, Any]] = []

    for grp in ["short", "near", "medium", "long"]:
        sub = aco_df[aco_df["case_group"] == grp]
        if sub.empty:
            continue
        tuned = sub[sub["beta"] == tuned_beta]
        ablat = sub[sub["beta"] == 0.0]

        tuned_ok = tuned[tuned["status"] == "ok"]
        ablat_ok = ablat[ablat["status"] == "ok"]

        # Pair by (map_name, case_id, seed) where both succeeded.
        paired = tuned_ok.merge(
            ablat_ok,
            on=["map_name", "case_id", "seed"],
            suffixes=("_tuned", "_beta0"),
        )
        diffs = paired["gap_tuned"] - paired["gap_beta0"]
        nonzero = diffs[diffs != 0.0]
        if len(nonzero) >= 1:
            stat, pval = wilcoxon(paired["gap_tuned"], paired["gap_beta0"])
        else:
            stat, pval = np.nan, np.nan

        stat_rows.append(
            {
                "case_group": grp,
                "tuned_beta": tuned_beta,
                "n_runs_each": len(tuned),
                "tuned_success_pct": len(tuned_ok) / len(tuned) * 100.0 if len(tuned) else 0.0,
                "beta0_success_pct": len(ablat_ok) / len(ablat) * 100.0 if len(ablat) else 0.0,
                "tuned_median_gap_pct": float(tuned_ok["gap"].median()) if len(tuned_ok) else np.nan,
                "beta0_median_gap_pct": float(ablat_ok["gap"].median()) if len(ablat_ok) else np.nan,
                "paired_valid_n": len(paired),
                "wilcoxon_stat": float(stat) if np.isfinite(stat) else np.nan,
                "wilcoxon_p_value": float(pval) if np.isfinite(pval) else np.nan,
            }
        )

    stats_df = pd.DataFrame(stat_rows)
    stats_df.to_csv(out_dir / "aco_ablation_wilcoxon.csv", index=False)

    # Bar + boxplot comparison figure.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    groups = stats_df["case_group"].tolist()
    x = np.arange(len(groups))
    width = 0.35

    ax1.bar(
        x - width / 2,
        stats_df["tuned_success_pct"],
        width,
        label=f"Tuned ACO ($\\beta={tuned_beta:g}$)",
        color="#1f77b4",
    )
    ax1.bar(
        x + width / 2,
        stats_df["beta0_success_pct"],
        width,
        label=r"No-heuristic ACO ($\beta=0$)",
        color="#ff7f0e",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Success rate (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Success Rate by Distance Group")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    near_sub = aco_df[(aco_df["case_group"] == "near") & (aco_df["status"] == "ok")]
    box_data = [
        near_sub[near_sub["beta"] == tuned_beta]["gap"].to_numpy(dtype=float),
        near_sub[near_sub["beta"] == 0.0]["gap"].to_numpy(dtype=float),
    ]
    ax2.boxplot(
        box_data,
        tick_labels=[f"Tuned ($\\beta={tuned_beta:g}$)", r"No hint ($\beta=0$)"],
        showfliers=True,
    )
    ax2.set_ylabel("Optimality gap vs. A* (%)")
    ax2.set_title("Gap Distribution on 'near' Cases (30 seeds)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        r"ACO $\beta = 0$ Ablation Study on MovingAI Tuning Set (30 seeds)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "aco_ablation_beta0.png", dpi=200)
    plt.close(fig)
    return stats_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-csv", type=Path, required=True)
    parser.add_argument("--ablation-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("results/aco-analysis"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    tuning_df = pd.read_csv(args.tuning_csv)
    params_map = _load_params_by_config(args.tuning_csv, tuning_df)
    summary = _summarize_tuning(tuning_df, params_map)
    summary.to_csv(args.out_dir / "aco_tuning_summary.csv", index=False)
    _plot_sensitivity(summary, args.out_dir / "aco_sensitivity_near.png", case_group="near")
    print(f"Wrote tuning summary & sensitivity plot to {args.out_dir}")

    if args.ablation_csv is not None and args.ablation_csv.is_file():
        ablation_stats = _analyze_ablation(args.ablation_csv, args.out_dir)
        print("\n=== Beta=0 Ablation (30 seeds) ===")
        print(ablation_stats.to_string(index=False))


if __name__ == "__main__":
    main()
