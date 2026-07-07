"""
Run the full Gap Profiling pipeline and produce the A0 report.

Usage:
    python -m src.profiling.run_profiling
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.seismic_sample import SeismicSample, SeismicMeta
from src.data.dataset import PatchDataset
from src.data.transforms import ComputeAllAttributes, Compose
from src.profiling.compare_domains import compare_domains, GapTracker
from src.profiling.report_generator import generate_report


def build_patch_dataset(config_name: str, n_patches: int = 100) -> PatchDataset:
    """Load a patch dataset from the pre-built patches directory."""
    patches_dir = PROJECT_ROOT / "data" / "patches" / config_name / "train"
    patches_list = sorted(patches_dir.glob("*.npz"))
    if not patches_list:
        raise FileNotFoundError(f"No patches found in {patches_dir}")

    patches_list = patches_list[:n_patches]
    amplitudes = []
    cleans = []
    noises = []

    for p in patches_list:
        data = np.load(p)
        amplitudes.append(data["amplitude"])
        if "clean" in data:
            cleans.append(data["clean"])
        if "noise" in data:
            noises.append(data["noise"])

    amplitudes = np.stack(amplitudes, axis=0)

    domain = "synthetic"
    survey = "Marmousi"

    # Infer from config name
    if "field" in config_name.lower():
        domain = "field"
    if "f3" in config_name.lower():
        survey = "F3"

    clean_arr = np.stack(cleans, axis=0) if cleans else None
    noise_arr = np.stack(noises, axis=0) if noises else None

    return PatchDataset(
        patches=amplitudes,
        survey=survey,
        domain=domain,
        clean_patches=clean_arr,
        noise_patches=noise_arr,
    )


def main():
    output_dir = PROJECT_ROOT / "experiments" / "a0_profiling" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_summary = {}

    # ================================================================
    # Comparison 1: Gaussian vs Clean (same domain, noise only)
    # ================================================================
    print("\n" + "=" * 60)
    print("COMPARISON 1: Synthetic+Gaussian vs Synthetic+Clean")
    print("  Tests noise effect within same domain")
    print("=" * 60)

    ds_gaussian = build_patch_dataset("marmousi_gaussian", n_patches=80)
    ds_clean = build_patch_dataset("marmousi_clean", n_patches=80)

    report1 = compare_domains(
        ds_gaussian, ds_clean,
        output_dir=str(output_dir / "gaussian_vs_clean"),
        n_patches=50,
    )
    generate_report(report1, str(output_dir / "gaussian_vs_clean"))
    results_summary["gaussian_vs_clean"] = {
        "gi": report1.gap_index,
        "dims": {d.name: d.metric for d in report1.dimensions},
    }
    print(f"  Gap Index: {report1.gap_index:.3f}")
    print(f"  (Expected: LOW — same domain, only noise differs)")

    # ================================================================
    # Comparison 2: Mixed vs Clean
    # ================================================================
    print("\n" + "=" * 60)
    print("COMPARISON 2: Synthetic+Mixed vs Synthetic+Clean")
    print("  Tests structured noise effect within same domain")
    print("=" * 60)

    ds_mixed = build_patch_dataset("marmousi_mixed", n_patches=80)

    report2 = compare_domains(
        ds_mixed, ds_clean,
        output_dir=str(output_dir / "mixed_vs_clean"),
        n_patches=50,
    )
    generate_report(report2, str(output_dir / "mixed_vs_clean"))
    results_summary["mixed_vs_clean"] = {
        "gi": report2.gap_index,
        "dims": {d.name: d.metric for d in report2.dimensions},
    }
    print(f"  Gap Index: {report2.gap_index:.3f}")
    print(f"  (Expected: MEDIUM — structured noise adds FK/Dip/Coherence gap)")

    # ================================================================
    # Comparison 3: Mixed vs Gaussian (different noise, same domain)
    # ================================================================
    print("\n" + "=" * 60)
    print("COMPARISON 3: Synthetic+Mixed vs Synthetic+Gaussian")
    print("  Tests noise-type effect independent of domain")
    print("=" * 60)

    report3 = compare_domains(
        ds_mixed, ds_gaussian,
        output_dir=str(output_dir / "mixed_vs_gaussian"),
        n_patches=50,
    )
    generate_report(report3, str(output_dir / "mixed_vs_gaussian"))
    results_summary["mixed_vs_gaussian"] = {
        "gi": report3.gap_index,
        "dims": {d.name: d.metric for d in report3.dimensions},
    }
    print(f"  Gap Index: {report3.gap_index:.3f}")
    print(f"  (Expected: MODERATE — noise-type difference in FK/Spectrum)")

    # ================================================================
    # Summary
    # ================================================================
    print("\n" + "=" * 60)
    print("PROFILING SUMMARY")
    print("=" * 60)
    print(f"\n{'Comparison':<35s} {'GI':>6s}")
    print("-" * 43)
    for name, info in results_summary.items():
        print(f"{name:<35s} {info['gi']:>6.3f}")

    print(f"\nDetailed reports saved to: {output_dir}/")

    # Gap Index baseline note
    print("\nNOTE: Without field data (F3), these comparisons are intra-domain.")
    print("The GI values establish BASELINE gap levels:")
    print("  - Gaussian vs Clean:   'pure noise' gap level")
    print("  - Mixed vs Gaussian:   'noise type' gap level")
    print("  - Mixed vs Clean:      'structured noise' gap level")
    print("\nWhen F3 field data is available, Synthetic vs Field comparisons")
    print("will reveal the TRUE domain gap (expected GI >> these baselines).")

    return results_summary


if __name__ == "__main__":
    main()
