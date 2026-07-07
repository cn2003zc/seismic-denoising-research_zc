"""
Paper-quality figure generation.

Consistent styling: 2-column TGRS/Geophysics format, seaborn theme,
300 dpi for submission, vector PDF for text.

Usage:
    from src.visualization import plot_gap_radar, plot_gi_decay, plot_denoising_comparison
"""

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ===================================================================
# Global style
# ===================================================================

# TGRS/Geophysics column widths
COL_WIDTH = 3.5     # inches (single column)
FULL_WIDTH = 7.0    # inches (double column)

# Color palette
COLORS = {
    "synthetic": "#1f77b4",
    "field":     "#d62728",
    "gaussian":  "#1f77b4",
    "mixed":     "#ff7f0e",
    "field_extracted": "#d62728",
    "baseline":  "#999999",
    "proposed":  "#2ca02c",
    "dip":       "#9467bd",
    "fk":        "#8c564b",
}

STYLE = {
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
}


def set_style():
    plt.rcParams.update(STYLE)


# ===================================================================
# Figure 1: Gap Radar Chart
# ===================================================================

def plot_gap_radar(
    dimension_names: list[str],
    gap_values: list[float],
    title: str = "Domain Gap Profile",
    save_path: Optional[str] = None,
):
    """Radar chart showing 6 gap dimensions."""
    set_style()
    n = len(dimension_names)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    values = gap_values + gap_values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(3.5, 3.5), subplot_kw={"projection": "polar"})
    ax.fill(angles, values, alpha=0.25, color=COLORS["synthetic"])
    ax.plot(angles, values, "o-", linewidth=1.5, color=COLORS["synthetic"], markersize=4)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dimension_names, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], fontsize=6)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=15)

    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig


# ===================================================================
# Figure 2: Gap Index Decay Curve
# ===================================================================

def plot_gi_decay(
    stages: list[str],
    gi_values: list[float],
    title: str = "Progressive Reduction of Domain Gap",
    save_path: Optional[str] = None,
):
    """GI decay curve across method stages."""
    set_style()
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.8))

    x = range(len(stages))
    ax.plot(x, gi_values, "o-", linewidth=2, markersize=6,
            color=COLORS["proposed"], markerfacecolor="white",
            markeredgewidth=1.5, markeredgecolor=COLORS["proposed"])
    ax.fill_between(x, gi_values, alpha=0.12, color=COLORS["proposed"])
    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=15, ha="right", fontsize=7)
    ax.set_ylabel("Gap Index (GI)", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.6)
    ax.grid(axis="y", alpha=0.25)

    for i, (stage, gi) in enumerate(zip(stages, gi_values)):
        ax.annotate(f"GI={gi:.2f}", (i, gi), textcoords="offset points",
                     xytext=(0, 10), ha="center", fontsize=7, fontweight="bold")

    ax.set_title(title, fontsize=10, fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig


# ===================================================================
# Figure 3: Denoising Comparison Panel
# ===================================================================

def plot_denoising_comparison(
    noisy: np.ndarray,
    clean: np.ndarray,
    denoised: dict[str, np.ndarray],  # method_name → result
    title: str = "Denoising Results",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    save_path: Optional[str] = None,
):
    """Side-by-side comparison of denoising results."""
    set_style()
    n_methods = len(denoised)
    n_cols = 2 + n_methods  # noisy + clean + methods
    fig, axes = plt.subplots(1, n_cols, figsize=(0.9 * n_cols + 1.5, 2.5))

    if vmin is None:
        vmin = min(noisy.min(), clean.min())
    if vmax is None:
        vmax = max(noisy.max(), clean.max())

    # Noisy
    axes[0].imshow(noisy, aspect="auto", cmap="seismic", vmin=vmin, vmax=vmax)
    axes[0].set_title("Noisy", fontsize=9, fontweight="bold")
    axes[0].axis("off")

    # Clean
    axes[1].imshow(clean, aspect="auto", cmap="seismic", vmin=vmin, vmax=vmax)
    axes[1].set_title("Clean (Ref.)", fontsize=9, fontweight="bold")
    axes[1].axis("off")

    # Methods
    for ax, (name, result) in zip(axes[2:], denoised.items()):
        ax.imshow(result, aspect="auto", cmap="seismic", vmin=vmin, vmax=vmax)
        ax.set_title(name, fontsize=9, fontweight="bold")
        ax.axis("off")

    fig.suptitle(title, fontsize=10, fontweight="bold", y=1.02)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig


# ===================================================================
# Figure 4: FK Spectrum Comparison
# ===================================================================

def plot_fk_comparison(
    fk_synthetic: np.ndarray,
    fk_field: np.ndarray,
    f_axis: Optional[np.ndarray] = None,
    k_axis: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
):
    """Side-by-side FK spectrum comparison."""
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.5))

    vmin = min(fk_synthetic.min(), fk_field.min())
    vmax = max(fk_synthetic.max(), fk_field.max())

    for ax, data, title in zip(
        axes,
        [fk_synthetic, fk_field, fk_synthetic - fk_field],
        ["Synthetic FK", "Field FK", "Difference (Syn − Field)"],
    ):
        im = ax.imshow(data, aspect="auto", origin="lower",
                        cmap="coolwarm", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xlabel("Wavenumber index", fontsize=8)
        ax.set_ylabel("Frequency index", fontsize=8)
        plt.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig


# ===================================================================
# Figure 5: Interaction Plot (Phase 3 ANOVA)
# ===================================================================

def plot_interaction(
    noise_levels: list[str],
    repr_levels: list[str],
    psnr_matrix: dict[str, list[float]],  # noise → [psnr per repr level]
    metric_name: str = "PSNR",
    save_path: Optional[str] = None,
):
    """Interaction plot for two-way ANOVA."""
    set_style()
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.8))

    x = range(len(repr_levels))
    for noise, color in zip(noise_levels, [COLORS["gaussian"], COLORS["mixed"], COLORS["field_extracted"]]):
        if noise in psnr_matrix:
            ax.plot(x, psnr_matrix[noise], "o-", linewidth=1.5, markersize=5,
                     label=noise, color=color, markerfacecolor="white",
                     markeredgewidth=1.2)

    ax.set_xticks(x)
    ax.set_xticklabels(repr_levels, fontsize=7)
    ax.set_ylabel(metric_name, fontsize=9)
    ax.legend(fontsize=7, title="Noise Type", title_fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_title(f"Interaction: Noise × Representation on {metric_name}", fontsize=10, fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig
