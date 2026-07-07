"""
Pipeline Validation: run A0 profiling on existing 2880 GR+clean patch pairs.

This validates the end-to-end profiling pipeline BEFORE F3 data arrives.
Results are labeled as PIPELINE VALIDATION, not formal experimental results.

Usage:
    python scripts/validate_profiling_pipeline.py
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.data.dataset import PatchDataset
from src.profiling.compare_domains import compare_domains
from src.profiling.report_generator import generate_report


def main():
    output_dir = PROJECT_ROOT / "experiments" / "a0_profiling" / "pipeline_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load existing patches --------------------------------------------
    # Check both project-local and parent-directory paths
    gr_path = PROJECT_ROOT / "data" / "marmousi" / "marmousi_gr_patches.npy"
    clean_path = PROJECT_ROOT / "data" / "marmousi" / "marmousi_clean_patches.npy"
    if not gr_path.exists():
        # Fallback to legacy parent-directory location
        gr_path = PROJECT_ROOT.parent / "breakthrough" / "marmousi_gr_patches.npy"
        clean_path = PROJECT_ROOT.parent / "marmousi_clean_patches.npy"

    if not gr_path.exists() or not clean_path.exists():
        print("ERROR: Existing patch files not found.")
        print(f"  GR: {gr_path}  ->  {gr_path.exists()}")
        print(f"  Clean: {clean_path}  ->  {clean_path.exists()}")
        print(f"  Expected locations:")
        print(f"    {PROJECT_ROOT / 'data' / 'marmousi' / 'marmousi_gr_patches.npy'}")
        print(f"    {PROJECT_ROOT.parent / 'breakthrough' / 'marmousi_gr_patches.npy'}")
        return

    print("Loading existing patches...")
    gr_patches = np.load(gr_path)       # (2880, 256, 256) — ground-roll noise
    clean_patches = np.load(clean_path)  # (2880, 256, 256) — clean synthetic

    print(f"  GR patches:    {gr_patches.shape}, std={gr_patches.std():.4f}")
    print(f"  Clean patches: {clean_patches.shape}, std={clean_patches.std():.4f}")

    # ---- Build datasets ---------------------------------------------------
    # Dataset 1: Clean synthetic (reference)
    ds_clean = PatchDataset(
        patches=clean_patches[:500],
        survey="Marmousi",
        domain="synthetic",
        clean_patches=clean_patches[:500],
    )

    # Dataset 2: Clean + GR noise (simulates "field-like" noisy data)
    # The GR patches ARE the noise — add them to clean
    noisy_patches = clean_patches[:500] + gr_patches[:500]
    ds_gr_noisy = PatchDataset(
        patches=noisy_patches,
        survey="Marmousi+GR",
        domain="synthetic",  # NOT field — this is pipeline validation
        noise_patches=gr_patches[:500],
        clean_patches=clean_patches[:500],
    )

    # Dataset 3: Clean + Gaussian (for comparison)
    rng = np.random.default_rng(42)
    gaussian_noise = rng.normal(0, gr_patches[:500].std(), clean_patches[:500].shape).astype(np.float32)
    ds_gaussian_noisy = PatchDataset(
        patches=clean_patches[:500] + gaussian_noise,
        survey="Marmousi+Gaussian",
        domain="synthetic",
        noise_patches=gaussian_noise,
        clean_patches=clean_patches[:500],
    )

    # ---- Run profiling comparisons ----------------------------------------
    print("\n" + "=" * 70)
    print("PIPELINE VALIDATION: Profiling (NOT formal experiment)")
    print("=" * 70)

    results = {}

    # Comparison 1: GR-noisy vs Clean
    print("\n[1/2] Synthetic+GR vs Synthetic+Clean")
    print("      This simulates the REAL gap: structured noise vs clean")
    report_gr = compare_domains(
        ds_gr_noisy, ds_clean,
        output_dir=str(output_dir / "gr_noisy_vs_clean"),
        n_patches=100,
    )
    generate_report(report_gr, str(output_dir / "gr_noisy_vs_clean"))
    results["gr_vs_clean"] = report_gr.gap_index

    # Comparison 2: Gaussian-noisy vs Clean
    print("\n[2/2] Synthetic+Gaussian vs Synthetic+Clean")
    print("      Baseline: unstructured noise vs clean")
    report_gauss = compare_domains(
        ds_gaussian_noisy, ds_clean,
        output_dir=str(output_dir / "gaussian_noisy_vs_clean"),
        n_patches=100,
    )
    generate_report(report_gauss, str(output_dir / "gaussian_noisy_vs_clean"))
    results["gaussian_vs_clean"] = report_gauss.gap_index

    # ---- Summary ----------------------------------------------------------
    print("\n" + "=" * 70)
    print("PIPELINE VALIDATION RESULTS")
    print("=" * 70)
    print(f"  GR (ground-roll) noisy vs Clean:   GI = {results['gr_vs_clean']:.3f}")
    print(f"  Gaussian noisy vs Clean:           GI = {results['gaussian_vs_clean']:.3f}")
    print(f"  Delta (GR benefit over Gaussian):  {results['gr_vs_clean'] - results['gaussian_vs_clean']:.3f}")
    print()
    print("  INTERPRETATION:")
    if results['gr_vs_clean'] > results['gaussian_vs_clean'] * 2:
        print("  ✓ GR noise creates LARGER gap than Gaussian — H1 supported.")
        print("  ✓ Structured noise affects more profiling dimensions.")
    else:
        print("  ⚠ GR gap similar to Gaussian — noise structure may not matter")
        print("  ⚠ for these particular patches.")
    print()
    print("  NOTE: This is PIPELINE VALIDATION, not formal experiment.")
    print("  Formal Domain Gap analysis requires FIELD data (F3 Block).")
    print(f"\n  Full report: {output_dir}/")


if __name__ == "__main__":
    main()
