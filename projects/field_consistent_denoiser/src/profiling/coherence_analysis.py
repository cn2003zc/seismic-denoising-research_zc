"""
Coherence distribution profiling (Dimension 5 of Gap Index).

Compares trace-to-trace local coherence between synthetic and field data.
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


def compute_coherence_gap(
    syn_samples: List[SeismicSample],
    fld_samples: List[SeismicSample],
    output_dir: str,
    seed: int = 42,
) -> DimensionGap:
    """Compare coherence distributions and return gap metric."""

    syn_coh = np.concatenate([
        s.attributes["coherence"].flatten()
        for s in syn_samples
        if "coherence" in s.attributes
    ])
    fld_coh = np.concatenate([
        s.attributes["coherence"].flatten()
        for s in fld_samples
        if "coherence" in s.attributes
    ])

    if len(syn_coh) == 0 or len(fld_coh) == 0:
        return DimensionGap(name="Coherence", metric=0.5, details={"error": "No coherence data"})

    # Filter NaN/Inf
    syn_coh = syn_coh[np.isfinite(syn_coh)]
    fld_coh = fld_coh[np.isfinite(fld_coh)]

    # ---- gap metrics ------------------------------------------------------
    # 1. Mean coherence difference (normalized)
    mean_gap = abs(np.mean(syn_coh) - np.mean(fld_coh))

    # 2. Coherence std difference
    std_gap = abs(np.std(syn_coh) - np.std(fld_coh))

    # 3. Low-coherence fraction (< 0.3)
    low_syn = np.mean(syn_coh < 0.3)
    low_fld = np.mean(fld_coh < 0.3)
    low_gap = abs(low_syn - low_fld)

    # 4. KS test
    n_sample = min(10000, len(syn_coh), len(fld_coh))
    _rng = np.random.RandomState(seed)
    ks_stat, ks_p = sp_stats.ks_2samp(
        _rng.choice(syn_coh, n_sample, replace=False),
        _rng.choice(fld_coh, n_sample, replace=False),
    )

    # ---- composite metric (0–1) -------------------------------------------
    gap_metric = min(1.0, max(0.0, 0.35 * mean_gap + 0.2 * std_gap + 0.25 * low_gap + 0.2 * min(1.0, ks_stat)))

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.hist(syn_coh, bins=50, range=(0, 1), density=True,
            alpha=0.5, label=f"Synthetic (μ={np.mean(syn_coh):.3f})", color="#1f77b4")
    ax.hist(fld_coh, bins=50, range=(0, 1), density=True,
            alpha=0.5, label=f"Field (μ={np.mean(fld_coh):.3f})", color="#d62728")
    ax.set_xlabel("Local Coherence", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Coherence Distribution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.2)

    ax = axes[1]
    metrics = ["Mean Gap", "Std Gap", "Low-Coh Gap", "KS Stat"]
    values = [mean_gap, std_gap, low_gap, min(1.0, ks_stat)]
    ax.bar(metrics, values, color=["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"], alpha=0.8)
    ax.set_ylabel("Gap Metric", fontsize=12)
    ax.set_title("Coherence Gap Components", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.2)
    for i, v in enumerate(values):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)

    fig.tight_layout()
    fig_path = os.path.join(output_dir, "coherence_gap.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return DimensionGap(
        name="Coherence",
        metric=gap_metric,
        p_value=float(ks_p),
        details={
            "syn_mean": float(np.mean(syn_coh)),
            "fld_mean": float(np.mean(fld_coh)),
            "mean_gap": mean_gap,
            "std_gap": std_gap,
            "low_coherence_gap": low_gap,
            "ks_stat": float(ks_stat),
        },
        figure_path=fig_path,
    )
