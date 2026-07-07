"""
FK energy distribution profiling (Dimension 3 of Gap Index).

Compares frequency-wavenumber spectra between synthetic and field data.
"""

from __future__ import annotations

import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..data.seismic_sample import SeismicSample
from .gap_models import DimensionGap


def compute_fk_gap(
    syn_samples: List[SeismicSample],
    fld_samples: List[SeismicSample],
    output_dir: str,
) -> DimensionGap:
    """Compare FK energy distributions and return gap metric."""

    # ---- average FK over all samples --------------------------------------
    syn_fk = None
    fld_fk = None
    f_axis, k_axis = None, None

    for s in syn_samples:
        if "fk" not in s.attributes:
            continue
        fk = s.attributes["fk"]
        if syn_fk is None:
            syn_fk = fk.copy()
        else:
            syn_fk += fk

    for s in fld_samples:
        if "fk" not in s.attributes:
            continue
        fk = s.attributes["fk"]
        if fld_fk is None:
            fld_fk = fk.copy()
        else:
            fld_fk += fk

    if syn_fk is None or fld_fk is None:
        return DimensionGap(
            name="FK",
            metric=0.5,
            details={"error": "No FK data in samples"},
        )

    syn_fk /= len(syn_samples)
    fld_fk /= len(fld_samples)

    # Use pre-computed axes if available
    if "fk_freq" in syn_samples[0].attributes:
        f_axis = syn_samples[0].attributes["fk_freq"]
        k_axis = syn_samples[0].attributes["fk_k"]

    # ---- gap metrics ------------------------------------------------------
    # 1. FK correlation
    fk_corr = np.corrcoef(syn_fk.flatten(), fld_fk.flatten())[0, 1]
    if np.isnan(fk_corr):
        fk_corr = 0.0
    corr_gap = (1.0 - fk_corr) / 2.0

    # 2. Energy concentration ratio (dB→power: 10**(dB/10), not 10**(dB/20))
    total_energy_syn = np.sum(10 ** (syn_fk / 10))
    total_energy_fld = np.sum(10 ** (fld_fk / 10))
    energy_ratio = min(total_energy_syn, total_energy_fld) / max(total_energy_syn, total_energy_fld, 1e-10)
    energy_gap = 1.0 - energy_ratio

    # 3. Ground-roll region analysis (low f, high |k|)
    nt, nx = syn_fk.shape
    if f_axis is not None and k_axis is not None:
        f_center = nt // 2
        k_center = nx // 2
        # Ground-roll quadrant: low frequency, high wavenumber
        f_mask = np.abs(f_axis) < 20.0
        k_mask = np.abs(k_axis) > np.percentile(np.abs(k_axis), 60)

        f_grid, k_grid = np.meshgrid(f_mask, k_mask, indexing="ij")
        gr_mask = f_grid & k_grid

        gr_energy_syn = np.sum(10 ** (syn_fk[gr_mask] / 10)) / (total_energy_syn + 1e-10)
        gr_energy_fld = np.sum(10 ** (fld_fk[gr_mask] / 10)) / (total_energy_fld + 1e-10)
        gr_gap = abs(gr_energy_syn - gr_energy_fld)
    else:
        gr_gap = 0.3  # placeholder

    # ---- composite metric (0–1) -------------------------------------------
    gap_metric = min(1.0, max(0.0, 0.4 * corr_gap + 0.3 * energy_gap + 0.3 * gr_gap))

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    vmin = min(syn_fk.min(), fld_fk.min())
    vmax = max(syn_fk.max(), fld_fk.max())

    def _plot_fk(ax, fk_data, title):
        im = ax.imshow(fk_data, aspect="auto", origin="lower",
                        cmap="seismic", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Wavenumber index", fontsize=11)
        ax.set_ylabel("Frequency index", fontsize=11)
        plt.colorbar(im, ax=ax, label="dB", shrink=0.8)

    _plot_fk(axes[0], syn_fk, "Synthetic FK")
    _plot_fk(axes[1], fld_fk, "Field FK")
    _plot_fk(axes[2], syn_fk - fld_fk, "FK Difference (Syn − Field)")

    fig.suptitle(
        f"FK Gap: Corr={fk_corr:.3f}, Energy Ratio={energy_ratio:.3f}, GR Gap={gr_gap:.3f}",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    fig_path = os.path.join(output_dir, "fk_gap.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return DimensionGap(
        name="FK",
        metric=gap_metric,
        details={
            "fk_correlation": float(fk_corr),
            "energy_ratio": float(energy_ratio),
            "ground_roll_gap": gr_gap,
        },
        figure_path=fig_path,
    )
