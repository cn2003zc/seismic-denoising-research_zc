"""
Domain comparison orchestrator.

``compare_domains(synthetic, field)`` computes the six profiling dimensions
and produces a ``GapReport`` with metrics, figures, and an aggregated
**Gap Index (GI)** — a dimensionless number 0–1 quantifying the synthetic-to-field
domain gap.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from ..data.dataset import SeismicDataset
from ..data.transforms import ComputeAllAttributes
from .gap_models import DimensionGap, GapReport
from .amplitude_stats import compute_amplitude_gap
from .spectrum_analysis import compute_spectrum_gap
from .fk_analysis import compute_fk_gap
from .dip_analysis import compute_dip_gap
from .coherence_analysis import compute_coherence_gap
from .phase_analysis import compute_phase_gap


# ====================================================================
# Main API
# ====================================================================

def compare_domains(
    synthetic: SeismicDataset,
    field: SeismicDataset,
    output_dir: str = "experiments/a0_profiling/results",
    compute_full_attributes: bool = True,
    n_patches: int = 100,
    seed: int = 42,
    weights: Optional[Dict[str, float]] = None,
) -> GapReport:
    """
    Profile the domain gap between synthetic and field datasets.

    Parameters
    ----------
    synthetic : SeismicDataset
        Synthetic seismic data.
    field : SeismicDataset
        Field seismic data.
    output_dir : str
        Directory for output figures and report JSON.
    compute_full_attributes : bool
        If True, pre-compute dip, FK, coherence, phase, and frequency
        for all samples before profiling (faster for repeated access).
    n_patches : int
        Number of samples to draw from each dataset.
    seed : int
        Random seed for reproducible sampling.
    weights : dict, optional
        Per-dimension weights for Gap Index.  Default: equal weights.

    Returns
    -------
    GapReport
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.RandomState(seed)

    # ---- sample from datasets ---------------------------------------------
    n_syn = min(n_patches, len(synthetic))
    n_fld = min(n_patches, len(field))
    syn_indices = rng.choice(len(synthetic), n_syn, replace=False)
    fld_indices = rng.choice(len(field), n_fld, replace=False)

    syn_samples = [synthetic[i] for i in syn_indices]
    fld_samples = [field[i] for i in fld_indices]

    # ---- pre-compute attributes if requested ------------------------------
    if compute_full_attributes:
        attr_transform = ComputeAllAttributes()
        syn_samples = [attr_transform(s) for s in syn_samples]
        fld_samples = [attr_transform(s) for s in fld_samples]

    # ---- run each profiling dimension -------------------------------------
    dims: List[DimensionGap] = []

    print("\n[1/6] Profiling Amplitude Statistics...")
    dims.append(compute_amplitude_gap(syn_samples, fld_samples, output_dir))

    print("[2/6] Profiling Noise Spectrum...")
    dims.append(compute_spectrum_gap(syn_samples, fld_samples, output_dir))

    print("[3/6] Profiling FK Energy Distribution...")
    dims.append(compute_fk_gap(syn_samples, fld_samples, output_dir))

    print("[4/6] Profiling Dip Distribution...")
    dims.append(compute_dip_gap(syn_samples, fld_samples, output_dir, seed=seed))

    print("[5/6] Profiling Coherence Distribution...")
    dims.append(compute_coherence_gap(syn_samples, fld_samples, output_dir, seed=seed))

    print("[6/6] Profiling Instantaneous Phase...")
    dims.append(compute_phase_gap(syn_samples, fld_samples, output_dir, seed=seed))

    # ---- compute Gap Index ------------------------------------------------
    if weights is None:
        weights = {d.name: 1.0 / len(dims) for d in dims}
    else:
        # Fill missing dimensions with equal weight, then normalize
        for d in dims:
            if d.name not in weights:
                weights[d.name] = 1.0 / len(dims)
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}

    gap_index = 0.0
    breakdown = {}
    for d in dims:
        w = weights.get(d.name, 1.0 / len(dims))
        gap_index += w * d.metric
        breakdown[d.name] = round(w * d.metric, 4)

    gap_index = min(1.0, max(0.0, gap_index))

    # ---- G_N / G_R layered aggregation ------------------------------------
    # Noise distribution dimensions
    noise_dims = {"Spectrum", "FK"}
    # Data representation dimensions
    repr_dims = {"Amplitude", "Dip", "Coherence", "Phase"}

    g_noise_vals = [d.metric for d in dims if d.name in noise_dims]
    g_repr_vals = [d.metric for d in dims if d.name in repr_dims]
    g_noise = float(np.mean(g_noise_vals)) if g_noise_vals else 0.5
    g_repr = float(np.mean(g_repr_vals)) if g_repr_vals else 0.5

    # ---- summary ----------------------------------------------------------
    significant_dims = [d for d in dims if d.is_significant()]
    syn_name = synthetic.meta.survey
    fld_name = field.meta.survey

    summary = (
        f"Profiled {n_syn} {syn_name} patches vs {n_fld} {fld_name} patches.\n"
        f"Gap Index: {gap_index:.3f} (0=identical, 1=maximally different).\n"
        f"{len(significant_dims)}/{len(dims)} dimensions show significant gap "
        f"(p < 0.01).\n"
    )

    report = GapReport(
        synthetic_name=syn_name,
        field_name=fld_name,
        dimensions=dims,
        gap_index=gap_index,
        gap_index_breakdown={
            "G_noise": g_noise,
            "G_representation": g_repr,
            **breakdown,
        },
        summary_text=summary,
        output_dir=output_dir,
    )

    # ---- save -------------------------------------------------------------
    report.save(os.path.join(output_dir, "gap_report.json"))
    report.print_summary()

    return report


# ====================================================================
# Gap Index decay tracking (for method evaluation)
# ====================================================================

class GapTracker:
    """Track Gap Index across different configurations.

    Used to show how GI decreases as Noise Gap and Representation Gap
    are progressively closed::

        Base (Synthetic + Gaussian) → GI = 0.82
        + Field-consistent Noise    → GI = 0.55
        + Field-consistent Repr.    → GI = 0.34
        + Noise-aware Adaptation    → GI = 0.18
    """

    def __init__(self, reference_field: SeismicDataset):
        self.reference_field = reference_field
        self.entries: List[Dict] = []

    def measure(self, name: str, dataset: SeismicDataset, n_patches: int = 100) -> float:
        report = compare_domains(
            dataset, self.reference_field,
            output_dir=f"experiments/a0_profiling/gi_tracking/{name}",
            n_patches=n_patches,
        )
        self.entries.append({"name": name, "gi": report.gap_index, "report": report})
        return report.gap_index

    def plot_curve(self, save_path: str | None = None) -> None:
        """Plot GI decay curve."""
        names = [e["name"] for e in self.entries]
        gis = [e["gi"] for e in self.entries]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(names, gis, "o-", linewidth=2, markersize=8, color="#1f77b4")
        ax.fill_between(range(len(names)), gis, alpha=0.15, color="#1f77b4")
        ax.set_ylabel("Gap Index (GI)", fontsize=13)
        ax.set_xlabel("Configuration", fontsize=13)
        ax.set_title("Progressive Reduction of Domain Gap", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
        ax.grid(axis="y", alpha=0.3)

        for i, (name, gi) in enumerate(zip(names, gis)):
            ax.annotate(
                f"GI={gi:.2f}",
                (i, gi),
                textcoords="offset points",
                xytext=(0, 14),
                ha="center",
                fontsize=10,
                fontweight="bold",
            )

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
