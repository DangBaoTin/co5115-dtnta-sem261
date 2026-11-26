"""Summary statistics and hypothesis tests (Wilcoxon / Mann-Whitney) (Owner: P5)."""

from __future__ import annotations

from typing import Any, Sequence


def summarize_distribution(values: Sequence[float]) -> dict[str, float]:
    """Compute median, IQR (Q1, Q3), mean, and 95% confidence interval."""
    raise NotImplementedError("summarize_distribution is owned by P5 and not implemented yet.")


def compare_paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Run a paired Wilcoxon signed-rank test on matched test cases."""
    raise NotImplementedError("compare_paired_wilcoxon is owned by P5 and not implemented yet.")


def compare_mann_whitney(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Run an unpaired Mann-Whitney U test between two sample distributions."""
    raise NotImplementedError("compare_mann_whitney is owned by P5 and not implemented yet.")
