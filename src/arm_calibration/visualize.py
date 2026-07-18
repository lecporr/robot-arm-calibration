"""Plots for residual calibration results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .evaluate import CalibrationReport


def plot_error_comparison(report: CalibrationReport, path: str | Path | None = None) -> Path | None:
    """Bar + histogram comparing positioning error before vs after calibration."""
    before_mm = report.per_sample_before * 1000
    after_mm = report.per_sample_after * 1000

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].bar(
        ["Before", "After"],
        [report.before.mean * 1000, report.after.mean * 1000],
        color=["#c44e52", "#4c72b0"],
        width=0.55,
    )
    axes[0].set_ylabel("Mean tip error (mm)")
    axes[0].set_title("Mean end-effector error")
    for i, val in enumerate([report.before.mean * 1000, report.after.mean * 1000]):
        axes[0].text(i, val + 0.15, f"{val:.2f}", ha="center", va="bottom", fontsize=10)

    bins = np.linspace(0, max(before_mm.max(), after_mm.max()) * 1.05, 25)
    axes[1].hist(before_mm, bins=bins, alpha=0.55, label="Before", color="#c44e52")
    axes[1].hist(after_mm, bins=bins, alpha=0.55, label="After", color="#4c72b0")
    axes[1].set_xlabel("Tip error (mm)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Error distribution")
    axes[1].legend()

    fig.suptitle(
        f"Residual calibration — {100 * report.mean_reduction_ratio:.1f}% mean error reduction",
        fontsize=12,
    )
    fig.tight_layout()

    if path is None:
        plt.show()
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_residual_field(
    q: np.ndarray,
    error: np.ndarray,
    pred: np.ndarray,
    path: str | Path | None = None,
) -> Path | None:
    """Scatter of true vs predicted residual magnitude."""
    true_norm = np.linalg.norm(error, axis=1) * 1000
    pred_norm = np.linalg.norm(pred, axis=1) * 1000

    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(true_norm, pred_norm, s=14, alpha=0.55, c="#4c72b0", edgecolors="none")
    lim = max(true_norm.max(), pred_norm.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="ideal")
    ax.set_xlabel("True residual ‖δ‖ (mm)")
    ax.set_ylabel("Predicted residual ‖δ̂‖ (mm)")
    ax.set_title("Residual model fit")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left")
    fig.tight_layout()

    if path is None:
        plt.show()
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
