"""
Automatic profiling report generator.

Produces a combined summary PDF and JSON with all profiling results.
"""

from __future__ import annotations

import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .gap_models import GapReport, DimensionGap


def generate_report(
    report: GapReport,
    output_dir: str = "experiments/a0_profiling/results",
) -> str:
    """Generate a combined summary PDF from a GapReport.

    Parameters
    ----------
    report : GapReport
        Completed profiling report from ``compare_domains``.
    output_dir : str
        Directory for the summary PDF.

    Returns
    -------
    str : Path to the generated PDF.
    """
    os.makedirs(output_dir, exist_ok=True)

    fig = _build_summary_figure(report)
    pdf_path = os.path.join(output_dir, "gap_summary.pdf")
    fig.savefig(pdf_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return pdf_path


def _build_summary_figure(report: GapReport) -> plt.Figure:
    """Build the multi-panel summary figure."""

    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.35)

    # ---- Title row --------------------------------------------------------
    fig.suptitle(
        f"Domain Gap Profiling: {report.synthetic_name} → {report.field_name}\n"
        f"Gap Index (GI) = {report.gap_index:.3f}",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    # ---- A: Radar chart (gap overview) ------------------------------------
    ax_radar = fig.add_subplot(gs[0, 0], polar=True)
    _plot_radar(ax_radar, report)

    # ---- B: Gap Index bar chart -------------------------------------------
    ax_gi = fig.add_subplot(gs[0, 1])
    _plot_gap_index_bars(ax_gi, report)

    # ---- C: Amplitude histograms ------------------------------------------
    ax_amp = fig.add_subplot(gs[0, 2])
    _add_dimension_preview(ax_amp, report, "Amplitude")

    # ---- D: Spectrum preview ----------------------------------------------
    ax_spec = fig.add_subplot(gs[0, 3])
    _add_dimension_preview(ax_spec, report, "Spectrum")

    # ---- E: FK preview ----------------------------------------------------
    ax_fk = fig.add_subplot(gs[1, 0])
    _add_dimension_preview(ax_fk, report, "FK")

    # ---- F: Dip preview ---------------------------------------------------
    ax_dip = fig.add_subplot(gs[1, 1])
    _add_dimension_preview(ax_dip, report, "Dip")

    # ---- G: Coherence preview ---------------------------------------------
    ax_coh = fig.add_subplot(gs[1, 2])
    _add_dimension_preview(ax_coh, report, "Coherence")

    # ---- H: Phase preview -------------------------------------------------
    ax_phase = fig.add_subplot(gs[1, 3])
    _add_dimension_preview(ax_phase, report, "Phase")

    # ---- I: Summary table -------------------------------------------------
    ax_table = fig.add_subplot(gs[2, :])
    _plot_summary_table(ax_table, report)

    return fig


def _plot_radar(ax, report: GapReport):
    """Radar chart of 6 gap dimensions."""
    dims = report.dimensions
    names = [d.name for d in dims]
    values = [d.metric for d in dims]

    n = len(names)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    ax.fill(angles, values, alpha=0.25, color="#1f77b4")
    ax.plot(angles, values, "o-", linewidth=2, color="#1f77b4", markersize=6)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], fontsize=7)
    ax.set_title("Gap Radar", fontsize=11, fontweight="bold")


def _plot_gap_index_bars(ax, report: GapReport):
    """Horizontal bar chart of per-dimension gap metrics."""
    dims = report.dimensions
    names = [d.name for d in dims]
    values = [d.metric for d in dims]
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(names)))

    y_pos = range(len(names))
    ax.barh(y_pos, values, color=colors, edgecolor="#333333", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Gap Metric", fontsize=10)
    ax.set_title("Per-Dimension Gap", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.2)

    for i, v in enumerate(values):
        ax.text(v + 0.02, i, f"{v:.3f}", va="center", fontsize=9)


def _add_dimension_preview(ax, report: GapReport, dim_name: str):
    """Try to load and show the figure for one dimension."""
    dim = next((d for d in report.dimensions if d.name == dim_name), None)
    if dim and dim.figure_path and os.path.exists(dim.figure_path):
        try:
            img = plt.imread(dim.figure_path)
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(f"{dim_name} (gap={dim.metric:.3f})", fontsize=10, fontweight="bold")
        except Exception:
            _placeholder(ax, dim_name, dim)
    else:
        _placeholder(ax, dim_name, dim)


def _placeholder(ax, dim_name, dim):
    ax.text(0.5, 0.5, f"[{dim_name}]\nfigure N/A",
            ha="center", va="center", fontsize=10, color="gray")
    ax.axis("off")


def _plot_summary_table(ax, report: GapReport):
    """Render a summary statistics table."""
    ax.axis("off")

    rows = [["Dimension", "Gap Metric", "p-value", "Significant?", "Key Detail"]]
    for d in report.dimensions:
        sig = "✓ YES" if d.is_significant() else "✗ no"
        detail = ""
        if d.details:
            # Pick one informative detail
            for k in ["wasserstein_norm", "centroid_gap", "fk_correlation",
                       "entropy_gap", "mean_gap", "uniformity_gap"]:
                if k in d.details:
                    detail = f"{k}={d.details[k]:.3f}"
                    break
        rows.append([
            d.name,
            f"{d.metric:.4f}",
            f"{d.p_value:.2e}" if d.p_value else "N/A",
            sig,
            detail,
        ])

    table = ax.table(
        cellText=rows,
        cellLoc="center",
        loc="center",
        colWidths=[0.12, 0.12, 0.12, 0.12, 0.32],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.6)

    # Header styling
    for col in range(5):
        cell = table[(0, col)]
        cell.set_facecolor("#333333")
        cell.set_text_props(color="white", fontweight="bold", fontsize=10)

    # Row styling
    for row in range(1, len(rows)):
        for col in range(5):
            cell = table[(row, col)]
            if row % 2 == 0:
                cell.set_facecolor("#f5f5f5")

    ax.set_title(
        f"Profiling Summary: {report.synthetic_name} → {report.field_name}    Gap Index = {report.gap_index:.3f}",
        fontsize=12, fontweight="bold", y=1.02,
    )
