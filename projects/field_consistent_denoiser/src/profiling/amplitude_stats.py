"""
Amplitude statistics profiling (Dimension 1 of Gap Index).

Compares the full amplitude distribution between synthetic and field data.
"""

from __future__ import annotations

import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sp_stats

from ..data.seismic_sample import SeismicSample
from .gap_models import DimensionGap


def compute_amplitude_gap(
    syn_samples: List[SeismicSample],
    fld_samples: List[SeismicSample],
    output_dir: str,
) -> DimensionGap:
    """Compare amplitude distributions and return gap metric."""

    syn_flat = np.concatenate([s.amplitude.flatten() for s in syn_samples])
    fld_flat = np.concatenate([s.amplitude.flatten() for s in fld_samples])

    # ---- per-distribution statistics --------------------------------------
    def distribution_stats(data: np.ndarray) -> dict:
        return {
            "mean": float(np.mean(data)),
            "std": float(np.std(data)),
            "variance": float(np.var(data)),
            "median": float(np.median(data)),
            "mad": float(np.median(np.abs(data - np.median(data)))),
            "skewness": float(sp_stats.skew(data)),
            "kurtosis": float(sp_stats.kurtosis(data)),
            "entropy": float(_estimate_entropy(data)),
            "p01": float(np.percentile(data, 1)),
            "p05": float(np.percentile(data, 5)),
            "p25": float(np.percentile(data, 25)),
            "p50": float(np.percentile(data, 50)),
            "p75": float(np.percentile(data, 75)),
            "p95": float(np.percentile(data, 95)),
            "p99": float(np.percentile(data, 99)),
        }

    syn_stats = distribution_stats(syn_flat)
    fld_stats = distribution_stats(fld_flat)

    # ---- gap metrics ------------------------------------------------------
    # 1. Wasserstein distance (Earth Mover's) via scipy
    wasserstein = float(sp_stats.wasserstein_distance(syn_flat, fld_flat))
    wasserstein_norm = wasserstein / (fld_stats["std"] + 1e-10)

    # 2. KS statistic
    ks_stat, ks_p = sp_stats.ks_2samp(
        syn_flat[:min(50000, len(syn_flat))],
        fld_flat[:min(50000, len(fld_flat))]
    )

    # 3. Jensen-Shannon divergence on histogram
    hist_syn, bins = np.histogram(syn_flat, bins=100, density=False)
    hist_fld, _ = np.histogram(fld_flat, bins=bins, density=False)
    hist_syn = hist_syn / hist_syn.sum()
    hist_fld = hist_fld / hist_fld.sum()
    js_div = _jensen_shannon(hist_syn, hist_fld)

    # ---- composite metric (0–1) -------------------------------------------
    # Normalize KS stat and wasserstein to [0,1] range
    ks_norm = min(1.0, ks_stat / 0.5)  # KS stat rarely exceeds 0.5 for meaningful gaps
    w_norm = min(1.0, wasserstein_norm / 5.0)
    js_norm = min(1.0, js_div / np.log(2))

    gap_metric = min(1.0, max(0.0, 0.4 * ks_norm + 0.3 * w_norm + 0.3 * js_norm))

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # 1. Overlaid histograms
    ax = axes[0]
    ax.hist(syn_flat, bins=100, density=True, alpha=0.5, label="Synthetic", color="#1f77b4")
    ax.hist(fld_flat, bins=100, density=True, alpha=0.5, label="Field", color="#d62728")
    ax.set_xlabel("Amplitude", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Amplitude Distribution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.2)

    # 2. Q-Q plot
    ax = axes[1]
    _qq_plot(syn_flat, fld_flat, ax, n_quantiles=2000)
    ax.set_title("Q-Q Plot (Synthetic vs Field)", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.2)

    # 3. Statistics comparison table
    ax = axes[2]
    ax.axis("off")
    table_data = [
        ["Statistic", "Synthetic", "Field", "Ratio"],
        ["Mean", f"{syn_stats['mean']:.3f}", f"{fld_stats['mean']:.3f}",
         f"{abs(syn_stats['mean'])/(abs(fld_stats['mean'])+1e-10):.2f}x"],
        ["Std", f"{syn_stats['std']:.3f}", f"{fld_stats['std']:.3f}",
         f"{abs(syn_stats['std'])/(abs(fld_stats['std'])+1e-10):.2f}x"],
        ["Skewness", f"{syn_stats['skewness']:.3f}", f"{fld_stats['skewness']:.3f}", "—"],
        ["Kurtosis", f"{syn_stats['kurtosis']:.3f}", f"{fld_stats['kurtosis']:.3f}", "—"],
        ["Entropy", f"{syn_stats['entropy']:.3f}", f"{fld_stats['entropy']:.3f}",
         f"{syn_stats['entropy']/(fld_stats['entropy']+1e-10):.2f}x"],
        ["KS stat", f"{ks_stat:.4f}", f"p={ks_p:.2e}", "—"],
        ["JS div", f"{js_div:.4f}", "", "—"],
    ]
    table = ax.table(cellText=table_data, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.3)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#e8e8e8")
            cell.set_fontsize(10)

    fig.tight_layout()
    fig_path = os.path.join(output_dir, "amplitude_gap.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return DimensionGap(
        name="Amplitude",
        metric=gap_metric,
        p_value=float(ks_p),
        details={
            **syn_stats,
            "wasserstein_norm": wasserstein_norm,
            "ks_statistic": ks_stat,
            "js_divergence": js_div,
        },
        figure_path=fig_path,
    )


# ====================================================================
# Helpers
# ====================================================================

def _estimate_entropy(data: np.ndarray, bins: int = 100) -> float:
    hist, _ = np.histogram(data, bins=bins, density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log(hist)) * (data.max() - data.min()) / bins)


def _jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    mask_p = p > 0
    kl_pm = np.sum(p[mask_p] * np.log(p[mask_p] / m[mask_p]))
    mask_q = q > 0
    kl_qm = np.sum(q[mask_q] * np.log(q[mask_q] / m[mask_q]))
    return float(0.5 * (kl_pm + kl_qm))


def _qq_plot(x: np.ndarray, y: np.ndarray, ax, n_quantiles: int = 1000):
    quantiles = np.linspace(0, 1, n_quantiles)
    x_q = np.quantile(x, quantiles)
    y_q = np.quantile(y, quantiles)
    ax.scatter(x_q, y_q, s=1, alpha=0.5, color="#333333")
    lims = [min(x_q.min(), y_q.min()), max(x_q.max(), y_q.max())]
    ax.plot(lims, lims, "r--", linewidth=1, alpha=0.7, label="y=x (identical)")
    ax.set_xlabel("Synthetic Quantiles", fontsize=11)
    ax.set_ylabel("Field Quantiles", fontsize=11)
    ax.legend(fontsize=9)
