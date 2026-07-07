"""
Noise power spectrum profiling (Dimension 2 of Gap Index).

Compares average amplitude spectra between synthetic and field noise.
"""

from __future__ import annotations

import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal
from scipy import stats as sp_stats

from ..data.seismic_sample import SeismicSample
from .gap_models import DimensionGap


def compute_spectrum_gap(
    syn_samples: List[SeismicSample],
    fld_samples: List[SeismicSample],
    output_dir: str,
) -> DimensionGap:
    """Compare noise/amplitude spectra and return gap metric."""

    dt = syn_samples[0].meta.dt
    nperseg = min(128, syn_samples[0].amplitude.shape[0] // 2)

    # ---- compute spectra for each sample (vectorized per-sample) ----------
    syn_spectra = []
    fld_spectra = []

    for s in syn_samples:
        traces = s.amplitude.T  # shape (nx, nt)
        f, Pxx = sp_signal.welch(traces, fs=1/dt, nperseg=nperseg, axis=-1)
        syn_spectra.append(10 * np.log10(Pxx + 1e-10))

    for s in fld_samples:
        traces = s.amplitude.T  # shape (nx, nt)
        f, Pxx = sp_signal.welch(traces, fs=1/dt, nperseg=nperseg, axis=-1)
        fld_spectra.append(10 * np.log10(Pxx + 1e-10))

    # Flatten list of arrays into single array (stack per-trace spectra)
    syn_spectra = np.concatenate(syn_spectra, axis=0)
    fld_spectra = np.concatenate(fld_spectra, axis=0)

    syn_mean = np.mean(syn_spectra, axis=0)
    syn_std = np.std(syn_spectra, axis=0)
    fld_mean = np.mean(fld_spectra, axis=0)
    fld_std = np.std(fld_spectra, axis=0)

    # ---- gap metrics ------------------------------------------------------
    # 1. Spectral centroid difference (normalized)
    def spectral_centroid(f_axis, spectrum):
        spectrum_linear = 10 ** (spectrum / 20)
        centroid = np.sum(f_axis * spectrum_linear) / (np.sum(spectrum_linear) + 1e-10)
        return centroid

    syn_centroid = spectral_centroid(f, syn_mean)
    fld_centroid = spectral_centroid(f, fld_mean)
    nyquist = 1.0 / (2 * dt) if dt > 0 else 125.0
    centroid_gap = abs(syn_centroid - fld_centroid) / nyquist

    # 2. Spectral correlation
    corr = np.corrcoef(syn_mean, fld_mean)[0, 1]
    if np.isnan(corr):
        corr = 0.0
    corr_gap = (1.0 - corr) / 2.0  # corr=1 → gap=0, corr=-1 → gap=1

    # 3. RMS difference of normalized spectra
    syn_norm = syn_mean - syn_mean.mean()
    fld_norm = fld_mean - fld_mean.mean()
    syn_norm /= (syn_norm.std() + 1e-10)
    fld_norm /= (fld_norm.std() + 1e-10)
    rms_diff = np.sqrt(np.mean((syn_norm - fld_norm) ** 2))
    rms_norm = min(1.0, rms_diff / 3.0)

    # 4. KS test on spectral shape
    ks_stat, ks_p = sp_stats.ks_2samp(syn_norm, fld_norm)

    # ---- composite metric (0–1) -------------------------------------------
    gap_metric = min(1.0, max(0.0, 0.35 * centroid_gap + 0.25 * corr_gap + 0.25 * rms_norm + 0.15 * min(1.0, ks_stat)))

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.fill_between(f, syn_mean - syn_std, syn_mean + syn_std, alpha=0.2, color="#1f77b4")
    ax.plot(f, syn_mean, color="#1f77b4", linewidth=2, label="Synthetic")
    ax.fill_between(f, fld_mean - fld_std, fld_mean + fld_std, alpha=0.2, color="#d62728")
    ax.plot(f, fld_mean, color="#d62728", linewidth=2, label="Field")
    ax.set_xlabel("Frequency [Hz]", fontsize=12)
    ax.set_ylabel("Power [dB]", fontsize=12)
    ax.set_title("Average Amplitude Spectrum", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.2)

    ax = axes[1]
    ax.plot(f, syn_norm, color="#1f77b4", linewidth=1.5, label="Synthetic (norm)")
    ax.plot(f, fld_norm, color="#d62728", linewidth=1.5, label="Field (norm)")
    ax.set_xlabel("Frequency [Hz]", fontsize=12)
    ax.set_ylabel("Normalized Power", fontsize=12)
    ax.set_title(
        f"Spectral Shape Comparison\nCentroid Δ={centroid_gap:.3f}, Corr={corr:.3f}, RMS={rms_norm:.3f}",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig_path = os.path.join(output_dir, "spectrum_gap.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return DimensionGap(
        name="Spectrum",
        metric=gap_metric,
        p_value=float(ks_p) if ks_p is not None else None,
        details={
            "syn_centroid_hz": float(syn_centroid),
            "fld_centroid_hz": float(fld_centroid),
            "centroid_gap": centroid_gap,
            "spectral_correlation": float(corr),
            "rms_diff": rms_norm,
            "ks_stat": float(ks_stat),
        },
        figure_path=fig_path,
    )
