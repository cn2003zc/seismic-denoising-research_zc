"""
Dip distribution profiling (Dimension 4 of Gap Index).

Compares local structural dip distributions via structure tensor.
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


def compute_dip_gap(
    syn_samples: List[SeismicSample],
    fld_samples: List[SeismicSample],
    output_dir: str,
    seed: int = 42,
) -> DimensionGap:
    """Compare dip distributions and return gap metric."""

    syn_dips = np.concatenate([
        s.attributes["dip"].flatten()
        for s in syn_samples
        if "dip" in s.attributes
    ])
    fld_dips = np.concatenate([
        s.attributes["dip"].flatten()
        for s in fld_samples
        if "dip" in s.attributes
    ])

    if len(syn_dips) == 0 or len(fld_dips) == 0:
        return DimensionGap(name="Dip", metric=0.5, details={"error": "No dip data"})

    # Remove extreme outliers (beyond 5× IQR)
    def clean_outliers(data):
        q1, q3 = np.percentile(data, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 5 * iqr, q3 + 5 * iqr
        return data[(data >= lo) & (data <= hi)]

    syn_dips = clean_outliers(syn_dips)
    fld_dips = clean_outliers(fld_dips)

    # ---- gap metrics ------------------------------------------------------
    # 1. Dip entropy (higher = more structural complexity)
    hist_syn, bins = np.histogram(syn_dips, bins=100, density=True)
    hist_fld, _ = np.histogram(fld_dips, bins=bins, density=True)
    hist_syn = hist_syn / (hist_syn.sum() + 1e-10)
    hist_fld = hist_fld / (hist_fld.sum() + 1e-10)

    def entropy(h):
        h_pos = h[h > 0]
        return float(-np.sum(h_pos * np.log2(h_pos)))

    e_syn = entropy(hist_syn)
    e_fld = entropy(hist_fld)
    ent_gap = abs(e_syn - e_fld) / max(e_syn, e_fld, 1.0)

    # 2. Dip range ratio (5th-95th percentile)
    syn_range = np.percentile(syn_dips, 95) - np.percentile(syn_dips, 5)
    fld_range = np.percentile(fld_dips, 95) - np.percentile(fld_dips, 5)
    range_gap = abs(syn_range - fld_range) / max(syn_range, fld_range, 1e-10)

    # 3. KS test
    n_sample = min(10000, len(syn_dips), len(fld_dips))
    _rng = np.random.RandomState(seed)
    ks_stat, ks_p = sp_stats.ks_2samp(
        _rng.choice(syn_dips, n_sample, replace=False),
        _rng.choice(fld_dips, n_sample, replace=False),
    )

    # ---- composite metric (0–1) -------------------------------------------
    gap_metric = min(1.0, max(0.0, 0.4 * ent_gap + 0.3 * range_gap + 0.3 * min(1.0, ks_stat)))

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    dip_range = max(abs(syn_dips).max(), abs(fld_dips).max(), 1e-6) * 0.8
    ax.hist(syn_dips, bins=80, range=(-dip_range, dip_range),
            density=True, alpha=0.5, label=f"Synthetic (E={e_syn:.2f})", color="#1f77b4")
    ax.hist(fld_dips, bins=80, range=(-dip_range, dip_range),
            density=True, alpha=0.5, label=f"Field (E={e_fld:.2f})", color="#d62728")
    ax.set_xlabel("Local Dip [ms/m]", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Dip Distribution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.2)

    ax = axes[1]
    ax.bar(
        ["Entropy Gap", "Range Gap", "KS Stat"],
        [ent_gap, range_gap, min(1.0, ks_stat)],
        color=["#1f77b4", "#ff7f0e", "#2ca02c"],
        alpha=0.8,
    )
    ax.set_ylabel("Gap Metric", fontsize=12)
    ax.set_title("Dip Gap Components", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.2)

    for i, v in enumerate([ent_gap, range_gap, min(1.0, ks_stat)]):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)

    fig.tight_layout()
    fig_path = os.path.join(output_dir, "dip_gap.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return DimensionGap(
        name="Dip",
        metric=gap_metric,
        p_value=float(ks_p),
        details={
            "syn_entropy": e_syn,
            "fld_entropy": e_fld,
            "entropy_gap": ent_gap,
            "syn_range": syn_range,
            "fld_range": fld_range,
            "range_gap": range_gap,
            "ks_stat": float(ks_stat),
        },
        figure_path=fig_path,
    )
