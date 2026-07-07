"""
One-command reproducible pipeline for the entire project.

Usage:
    python scripts/run_all.py --phase 1       # Data generation (Marmousi + noise + patches)
    python scripts/run_all.py --phase 2       # A0 Domain Gap Profiling
    python scripts/run_all.py --phase 3       # Validation experiment (NOT formal — pipeline test)
    python scripts/run_all.py --phase 4       # NOT YET — requires Phase 3 results
    python scripts/run_all.py --all           # Run everything available (Phases 1-3)
    python scripts/run_all.py --status        # Show what's done and what's pending
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)


def run(cmd: str, desc: str = "", required: bool = True):
    print(f"\n{'─'*60}")
    print(f"  {desc}")
    print(f"{'─'*60}")
    result = subprocess.run(cmd, shell=True, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        msg = f"Command failed (exit {result.returncode}): {cmd}"
        if required:
            raise RuntimeError(f"FATAL: {msg}")
        else:
            print(f"  WARNING: {msg}")
    return result


def phase_1():
    """Generate all synthetic data."""
    run("python -m src.data.generate_marmousi --nt 1024 --nx 512",
        "Phase 1.1: Marmousi synthetic data")
    run("python -m src.data.build_dataset --all --nt 1024 --nx 512 --n-patches 300",
        "Phase 1.2-1.5: Noise variants + patch extraction")


def phase_2():
    """Run A0 Domain Gap Profiling."""
    # Validate Phase 1 outputs exist
    _validate_phase_outputs("Phase 1", [
        "data/patches/marmousi_clean/train",
        "data/patches/marmousi_gaussian/train",
    ])
    run("python scripts/validate_profiling_pipeline.py",
        "Phase 2: A0 Pipeline Validation (GR patches)")
    run("python -m src.profiling.run_profiling",
        "Phase 2: A0 Intra-domain baseline profiling")


def phase_3():
    """Run Phase 3 validation experiment."""
    _validate_phase_outputs("Phase 2", [
        "experiments/a0_profiling/results/synthetic_vs_f3/gap_report.json",
    ])
    run("python -m src.experiments.run_validation",
        "Phase 3: 3x4 factorial validation experiment (NOT formal)")


def _validate_phase_outputs(phase_name: str, required_paths: list[str]):
    """Check that required outputs from a previous phase exist."""
    missing = []
    for p in required_paths:
        path = PROJECT_ROOT / p
        if not path.exists() or (path.is_dir() and not any(path.glob("*"))):
            missing.append(p)
    if missing:
        raise RuntimeError(
            f"{phase_name} outputs missing: {missing}\n"
            f"Run the earlier phase first."
        )


def check_status():
    """Report on project status, including basic completeness checks."""
    print("\n" + "=" * 60)
    print("  PROJECT STATUS")
    print("=" * 60)

    checks = [
        ("Marmousi clean data", "data/marmousi/clean_seismic.npy", "Phase 1.1", "file"),
        ("Gaussian noisy variant", "data/marmousi/noisy_variants/gaussian.npy", "Phase 1.2", "file"),
        ("Mixed noisy variant", "data/marmousi/noisy_variants/mixed.npy", "Phase 1.2", "file"),
        ("Field noisy variant", "data/marmousi/noisy_variants/field_extracted.npy", "Phase 1.3 (needs F3)", "file"),
        ("Patches (clean)", "data/patches/marmousi_clean/train", "Phase 1.5", "dir"),
        ("Patches (gaussian)", "data/patches/marmousi_gaussian/train", "Phase 1.5", "dir"),
        ("F3 field volume", "data/f3/volume.npy", "Phase 1 (F3 download needed)", "file"),
        ("F3 noise bank", "data/f3/noise_bank.npy", "Phase 1 (F3 processing)", "file"),
        ("A0 Profiling results", "experiments/a0_profiling/results/synthetic_vs_f3/gap_report.json", "Phase 2", "file"),
        ("A0 Pipeline validation", "experiments/a0_profiling/pipeline_validation", "Phase 2", "dir"),
        ("Phase 3 results", "experiments/a_validation/all_results.json", "Phase 3", "file"),
    ]

    for name, path, phase, check_type in checks:
        full_path = PROJECT_ROOT / path
        if check_type == "dir":
            if full_path.is_dir():
                file_count = len(list(full_path.glob("*")))
                status = f"[{file_count:>3d}]" if file_count > 0 else "[PEND]"
            else:
                status = "[PEND]"
        else:
            if full_path.is_file():
                size = full_path.stat().st_size
                status = f"[{size//1024:>3d}KB]" if size > 0 else "[EMPTY]"
            else:
                status = "[PEND]"
        print(f"  {status} {name:30s}  ({phase})")

    # Count code
    py_files = list(PROJECT_ROOT.glob("src/**/*.py")) + list(PROJECT_ROOT.glob("scripts/*.py"))
    total_lines = 0
    for f in py_files:
        with open(f, encoding="utf-8", errors="ignore") as fh:
            total_lines += len(fh.readlines())
    print(f"\n  Code: {len(py_files)} Python files, ~{total_lines} lines total")


def main():
    parser = argparse.ArgumentParser(description="Field-Consistent Seismic Denoiser — run pipeline")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3, 4], help="Run specific phase")
    parser.add_argument("--all", action="store_true", help="Run all available phases (1-3)")
    parser.add_argument("--status", action="store_true", help="Show project status")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    args = parser.parse_args()

    if args.status:
        check_status()
        return

    if args.dry_run:
        print("Dry run — would execute:")
        if args.phase == 1:
            print("  Phase 1: Generate synthetic data")
        elif args.phase == 2:
            print("  Phase 2: Run A0 profiling")
        elif args.phase == 3:
            print("  Phase 3: Run validation experiment")
        return

    if args.phase == 1 or args.all:
        phase_1()
    if args.phase == 2 or args.all:
        phase_2()
    if args.phase == 3 or args.all:
        phase_3()

    check_status()


if __name__ == "__main__":
    main()
