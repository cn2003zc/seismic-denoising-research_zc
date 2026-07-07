"""
Instantaneous phase distribution profiling (Dimension 6 of Gap Index).

Compares phase uniformity between synthetic and field data.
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


def compute_phase_gap(
    syn_samples: List[SeismicSample],
    fld_samples: List[SeismicSample],
    output_dir: str,
    seed: int = 42,
) -> DimensionGap:
    """Compare instantaneous phase distributions and return gap metric."""

    syn_phase = np.concatenate([
        s.attributes["instantaneous_phase"].flatten()
        for s in syn_samples
        if "instantaneous_phase" in s.attributes
    ])
    fld_phase = np.concatenate([
        s.attributes["instantaneous_phase"].flatten()
        for s in fld_samples
        if "instantaneous_phase" in s.attributes
    ])

    if len(syn_phase) == 0 or len(fld_phase) == 0:
        return DimensionGap(name="Phase", metric=0.5, details={"error": "No phase data"})

    # ---- gap metrics ------------------------------------------------------
    # 1. KS test against uniform distribution [-π, π]
    syn_ks, _ = sp_stats.kstest(
        syn_phase[:min(50000, len(syn_phase))] / np.pi,
        lambda x: sp_stats.uniform.cdf(x, loc=-1, scale=2),
    )
    fld_ks, _ = sp_stats.kstest(
        fld_phase[:min(50000, len(fld_phase))] / np.pi,
        lambda x: sp_stats.uniform.cdf(x, loc=-1, scale=2),
    )
    uniformity_gap = abs(syn_ks - fld_ks)

    # 2. Rayleigh test (circular uniformity) statistics
    syn_r = _rayleigh_r(syn_phase)
    fld_r = _rayleigh_r(fld_phase)
    rayleigh_gap = abs(syn_r - fld_r)

    # 3. KS test between synthetic and field phase distributions
    n_sample = min(10000, len(syn_phase), len(fld_phase))
    _rng = np.random.RandomState(seed)
    ks_stat, ks_p = sp_stats.ks_2samp(
        _rng.choice(syn_phase, n_sample, replace=False),
        _rng.choice(fld_phase, n_sample, replace=False),
    )

    # ---- composite metric (0–1) -------------------------------------------
    gap_metric = min(1.0, max(0.0, 0.35 * uniformity_gap + 0.35 * rayleigh_gap + 0.3 * min(1.0, ks_stat)))

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 1. Phase polar histogram
    ax = axes[0]
    bins = 72
    syn_hist, edges = np.histogram(syn_phase, bins=bins, range=(-np.pi, np.pi), density=True)
    fld_hist, _ = np.histogram(fld_phase, bins=bins, range=(-np.pi, np.pi), density=True)
    theta = (edges[:-1] + edges[1:]) / 2

    ax.plot(theta, syn_hist, color="#1f77b4", linewidth=2, label=f"Synthetic (R={syn_r:.3f})")
    ax.plot(theta, fld_hist, color="#d62728", linewidth=2, label=f"Field (R={fld_r:.3f})")
    ax.axhline(y=1/(2*np.pi), color="gray", linestyle="--", linewidth=0.8, label="Uniform")
    ax.set_xlabel("Phase [rad]", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Instantaneous Phase Distribution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(-np.pi, np.pi)

    # 2. Gap components
    ax = axes[1]
    metrics = ["Uniformity Gap", "Rayleigh Gap", "KS Stat"]
    values = [uniformity_gap, rayleigh_gap, min(1.0, ks_stat)]
    ax.bar(metrics, values, color=["#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.8)
    ax.set_ylabel("Gap Metric", fontsize=12)
    ax.set_title("Phase Gap Components", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.2)
    for i, v in enumerate(values):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)

    fig.tight_layout()
    fig_path = os.path.join(output_dir, "phase_gap.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return DimensionGap(
        name="Phase",
        metric=gap_metric,
        p_value=float(ks_p),
        details={
            "syn_ks_uniformity": float(syn_ks),
            "fld_ks_uniformity": float(fld_ks),
            "uniformity_gap": uniformity_gap,
            "syn_rayleigh_r": syn_r,
            "fld_rayleigh_r": fld_r,
            "rayleigh_gap": rayleigh_gap,
            "ks_stat": float(ks_stat),
        },
        figure_path=fig_path,
    )


def _rayleigh_r(phase: np.ndarray) -> float:
    """Rayleigh R statistic for circular uniformity (0 = uniform, 1 = perfectly aligned)."""
    n = len(phase)
    C = np.sum(np.cos(phase))
    S = np.sum(np.sin(phase))
    return float(np.sqrt(C**2 + S**2) / n)
