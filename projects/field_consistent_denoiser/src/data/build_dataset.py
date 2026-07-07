"""
Dataset builder: orchestrates synthetic data generation, noise injection,
patch extraction, and train/val/test split organization.

Usage:
    python -m src.data.build_dataset --all
    python -m src.data.build_dataset --marmousi-only
    python -m src.data.build_dataset --f3-path /path/to/f3.sgy
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"


# ===================================================================
# Marmousi generation
# ===================================================================

def build_marmousi(
    nt: int = 1024,
    nx: int = 512,
    dt: float = 0.004,
    dx: float = 25.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate clean Marmousi seismic data."""
    from .generate_marmousi import generate

    output_dir = DATA_ROOT / "marmousi"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if already generated
    clean_path = output_dir / "clean_seismic.npy"
    if clean_path.exists():
        print(f"[Marmousi] Loading existing clean data from {clean_path}")
        return np.load(clean_path)

    print(f"[Marmousi] Generating {nt}×{nx} synthetic model...")
    seismic, velocity = generate(nt=nt, nx=nx, dt=dt, dx=dx, seed=seed)
    np.save(clean_path, seismic)
    np.save(output_dir / "velocity_model.npy", velocity)
    print(f"[Marmousi] Saved to {output_dir}/")
    return seismic


# ===================================================================
# Noise variant generation
# ===================================================================

def build_noisy_variants(
    clean: np.ndarray,
    noise_bank: Optional[np.ndarray] = None,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate noisy variants of the clean Marmousi data."""
    from .noise_utils import GaussianNoiseGenerator, MixedNoiseGenerator, FieldNoiseGenerator

    output_dir = DATA_ROOT / "marmousi" / "noisy_variants"
    output_dir.mkdir(parents=True, exist_ok=True)
    shape = clean.shape
    rng = np.random.default_rng(seed)

    variants = {"clean": clean}

    # ---- Gaussian -------------------------------------------------
    gaussian_path = output_dir / "gaussian.npy"
    if gaussian_path.exists():
        variants["gaussian"] = np.load(gaussian_path)
        print(f"[Noise] Loaded Gaussian variant")
    else:
        gauss_gen = GaussianNoiseGenerator(std=0.1, seed=seed)
        noise = gauss_gen.generate(shape)
        variants["gaussian"] = (clean + noise).astype(np.float32)
        np.save(gaussian_path, variants["gaussian"])
        np.save(output_dir / "gaussian_noise.npy", noise)
        print(f"[Noise] Generated Gaussian variant (noise std=0.1)")

    # ---- Mixed ----------------------------------------------------
    mixed_path = output_dir / "mixed.npy"
    if mixed_path.exists():
        variants["mixed"] = np.load(mixed_path)
        print(f"[Noise] Loaded Mixed variant")
    else:
        mixed_gen = MixedNoiseGenerator(seed=seed)
        noise = mixed_gen.generate(shape)
        variants["mixed"] = (clean + noise).astype(np.float32)
        np.save(mixed_path, variants["mixed"])
        np.save(output_dir / "mixed_noise.npy", noise)
        print(f"[Noise] Generated Mixed variant (gaussian+linear+spikes)")

    # ---- Field-extracted ------------------------------------------
    field_path = output_dir / "field_extracted.npy"
    if field_path.exists():
        variants["field_extracted"] = np.load(field_path)
        print(f"[Noise] Loaded Field-extracted variant")
    elif noise_bank is not None:
        field_gen = FieldNoiseGenerator(noise_bank, seed=seed)
        noise = field_gen.generate(shape)
        variants["field_extracted"] = (clean + noise).astype(np.float32)
        np.save(field_path, variants["field_extracted"])
        print(f"[Noise] Generated Field-extracted variant")
    else:
        print(f"[Noise] Skipped Field-extracted variant (no noise bank)")

    return variants


# ===================================================================
# Patch extraction
# ===================================================================

def extract_patches(
    data: np.ndarray,
    patch_size: tuple[int, int] = (128, 128),
    stride: int = 64,
    noise_data: Optional[np.ndarray] = None,
    clean_data: Optional[np.ndarray] = None,
    domain: str = "synthetic",
    survey: str = "Marmousi",
) -> list[dict]:
    """Extract overlapping patches from seismic data.

    Returns list of dicts with 'amplitude', 'noise' (optional), 'clean' (optional),
    'meta' keys — ready to save as .npz files.
    """
    nt, nx = data.shape
    pt, px = patch_size
    patches = []

    for it in range(0, nt - pt + 1, stride):
        for ix in range(0, nx - px + 1, stride):
            patch = {
                "amplitude": data[it:it+pt, ix:ix+px],
                "meta": {
                    "survey": survey,
                    "domain": domain,
                    "dt": 0.004,
                    "dx": 25.0,
                    "nt": pt,
                    "nx": px,
                    "it_offset": it,
                    "ix_offset": ix,
                },
            }
            if noise_data is not None:
                patch["noise"] = noise_data[it:it+pt, ix:ix+px]
            if clean_data is not None:
                patch["clean"] = clean_data[it:it+pt, ix:ix+px]
            patches.append(patch)

    return patches


def save_patches(
    patches: list[dict],
    output_dir: Path,
    prefix: str = "patch",
    max_patches: Optional[int] = None,
):
    """Save patches as .npz files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    indices = np.random.default_rng(42).choice(
        len(patches),
        min(len(patches), max_patches or len(patches)),
        replace=False,
    )

    for i, idx in enumerate(sorted(indices)):
        p = patches[idx]
        np.savez_compressed(output_dir / f"{prefix}_{i:05d}.npz", **p)

    print(f"  Saved {len(indices)} patches to {output_dir}/")


# ===================================================================
# F3 data loading (preliminary — expanded when data is downloaded)
# ===================================================================

def load_f3_data(f3_dir: str) -> Optional[np.ndarray]:
    """Attempt to load F3 data from a directory.

    Supports .npy (pre-converted) or .sgy (raw SEG-Y) formats.
    """
    f3_path = Path(f3_dir)

    # Try volume first, then amplitude — skip noise_bank (3D patches)
    for name in ["volume.npy", "amplitude.npy", "seismic.npy", "f3.npy"]:
        p = f3_path / name
        if p.exists():
            print(f"[F3] Loading {p}")
            return np.load(p)

    # Try SEG-Y
    sgy_matches = list(f3_path.glob("*.sgy")) + list(f3_path.glob("*.segy"))
    if sgy_matches:
        print(f"[F3] Loading SEG-Y: {sgy_matches[0]}")
        return _load_segy(sgy_matches[0])

    print(f"[F3] No supported data found in {f3_dir}")
    print(f"     Supported: .npy (pre-converted) or .sgy/.segy")
    return None


def _load_segy(path: Path) -> np.ndarray:
    """Load a SEG-Y file into a 2D numpy array."""
    try:
        import segyio
    except ImportError:
        print("  segyio not installed. Install with: pip install segyio")
        print("  Alternatively, convert your SEG-Y to .npy with obspy or segyio")
        raise

    with segyio.open(str(path), "r", strict=False) as f:
        n_traces = f.tracecount
        n_samples = f.samples.size
        data = np.zeros((n_samples, n_traces), dtype=np.float32)
        for i in range(n_traces):
            data[:, i] = f.trace[i]

    print(f"  Loaded {n_traces} traces × {n_samples} samples")
    return data


# ===================================================================
# Main build pipeline
# ===================================================================

def build_all(
    marmousi_shape: tuple = (1024, 512),
    patch_size: tuple = (128, 128),
    stride: int = 64,
    seed: int = 42,
    f3_dir: Optional[str] = None,
    n_patches_per_config: int = 500,
    val_split: float = 0.15,
    test_split: float = 0.15,
):
    """Run the full dataset build pipeline."""
    rng = np.random.default_rng(seed)
    patches_dir = DATA_ROOT / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    # ================================================================
    # 1. Generate / load Marmousi clean data
    # ================================================================
    print("\n" + "="*60)
    print("STEP 1: Marmousi Synthetic Data")
    print("="*60)
    marmousi_clean = build_marmousi(
        nt=marmousi_shape[0], nx=marmousi_shape[1], seed=seed,
    )

    # ================================================================
    # 2. Build noise bank from F3 (if available)
    # ================================================================
    noise_bank = None
    if f3_dir is not None:
        print("\n" + "="*60)
        print("STEP 2: Field Noise Bank")
        print("="*60)
        f3_data = load_f3_data(f3_dir)
        if f3_data is not None:
            from .noise_utils import FieldNoiseExtractor
            extractor = FieldNoiseExtractor(seed=seed)
            noise_bank = extractor.build_noise_bank(
                f3_data,
                patch_size=patch_size,
                stride=stride // 2,
                n_patches=300,
            )
            np.save(DATA_ROOT / "f3" / "noise_bank.npy", noise_bank)
    else:
        print("\n[Skip] No F3 directory provided — field noise bank not built")
        print("  To include field noise: --f3-dir /path/to/f3/")

    # ================================================================
    # 3. Generate noisy variants
    # ================================================================
    print("\n" + "="*60)
    print("STEP 3: Noisy Variants")
    print("="*60)
    variants = build_noisy_variants(marmousi_clean, noise_bank, seed=seed)

    # ================================================================
    # 4. Extract and save patches for each configuration
    # ================================================================
    print("\n" + "="*60)
    print("STEP 4: Patch Extraction")
    print("="*60)

    # Input representation variants (for Phase A: 4 levels)
    #   B1: Amplitude only (saved as-is)
    #   B2-B4: FK and Dip attributes are computed on-the-fly during training
    #          via transforms — no separate data needed.

    configs = [
        # (name, noisy_data, noise_data, domain)
        ("marmousi_clean", marmousi_clean, None, "synthetic"),
    ]

    for variant_name, variant_data in variants.items():
        if variant_name == "clean":
            continue
        noise_path = DATA_ROOT / "marmousi" / "noisy_variants" / f"{variant_name}_noise.npy"
        noise_data = np.load(noise_path) if noise_path.exists() else None
        configs.append(
            (f"marmousi_{variant_name}", variant_data, noise_data, "synthetic")
        )

    for config_name, data, noise, domain in configs:
        print(f"\n  [{config_name}]")
        nt, nx = data.shape

        # --- Spatial region split to prevent data leakage across splits ---
        # Divide the trace axis into train / val / test regions.
        # Patches are extracted within each region independently so that
        # overlapping patches (when stride < patch_size) never cross a
        # split boundary.
        nx_train = int(nx * (1.0 - val_split - test_split))
        nx_val   = int(nx * val_split)

        regions = [
            ("train", 0, nx_train),
            ("val",   nx_train, nx_train + nx_val),
            ("test",  nx_train + nx_val, nx),
        ]
        for split_name, x_start, x_end in regions:
            region_data = data[:, x_start:x_end]
            region_noise = noise[:, x_start:x_end] if noise is not None else None
            region_clean = marmousi_clean[:, x_start:x_end]

            patches = extract_patches(
                data=region_data,
                patch_size=patch_size,
                stride=stride,
                noise_data=region_noise,
                clean_data=region_clean,
                domain=domain,
                survey="Marmousi",
            )
            out_dir = patches_dir / config_name / split_name
            max_n = n_patches_per_config if split_name == "train" else max(50, n_patches_per_config // 4)
            save_patches(patches, out_dir, prefix="patch", max_patches=max_n)

    # ================================================================
    # 5. Save dataset manifest
    # ================================================================
    manifest = {
        "marmousi_shape": list(marmousi_shape),
        "patch_size": list(patch_size),
        "stride": stride,
        "seed": seed,
        "configs": [c[0] for c in configs],
        "noise_bank_shape": list(noise_bank.shape) if noise_bank is not None else None,
    }
    with open(patches_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "="*60)
    print("DATASET BUILD COMPLETE")
    print("="*60)
    print(f"Output directory: {patches_dir}/")
    print(f"Configurations:  {len(configs)}")
    print(f"Manifest:        {patches_dir / 'manifest.json'}")


# ===================================================================
# CLI
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="Build seismic denoising dataset")
    parser.add_argument("--all", action="store_true", help="Run full build pipeline")
    parser.add_argument("--marmousi-only", action="store_true",
                        help="Only generate Marmousi synthetic data")
    parser.add_argument("--f3-dir", type=str, default=None,
                        help="Path to F3 data directory (.npy or .sgy)")
    parser.add_argument("--nt", type=int, default=1024)
    parser.add_argument("--nx", type=int, default=512)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-patches", type=int, default=500,
                        help="Max patches per train config")
    args = parser.parse_args()

    if args.marmousi_only:
        build_marmousi(nt=args.nt, nx=args.nx, seed=args.seed)
    elif args.all:
        build_all(
            marmousi_shape=(args.nt, args.nx),
            patch_size=(args.patch_size, args.patch_size),
            stride=args.stride,
            seed=args.seed,
            f3_dir=args.f3_dir,
            n_patches_per_config=args.n_patches,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
