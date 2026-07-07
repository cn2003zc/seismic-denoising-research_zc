"""=== Support ===
Prepare Marmousi + synthetic ground-roll supervised patches.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.seismic_swp.synthetic_ground_roll import GroundRollConfig, add_ground_roll


def extract_patches(clean: np.ndarray, noisy: np.ndarray, noise: np.ndarray, patch_t: int, patch_x: int, stride_t: int, stride_x: int):
    patches = []
    for t0 in range(0, clean.shape[0] - patch_t + 1, stride_t):
        for x0 in range(0, clean.shape[1] - patch_x + 1, stride_x):
            patches.append(
                {
                    "clean": clean[t0 : t0 + patch_t, x0 : x0 + patch_x],
                    "noisy": noisy[t0 : t0 + patch_t, x0 : x0 + patch_x],
                    "noise": noise[t0 : t0 + patch_t, x0 : x0 + patch_x],
                    "t0": t0,
                    "x0": x0,
                }
            )
    return patches


def save_split(patches: list[dict], out_dir: Path, seed: int, val_fraction: float, test_fraction: float) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(patches))
    n_test = int(round(len(order) * test_fraction))
    n_val = int(round(len(order) * val_fraction))
    split_indices = {
        "test": order[:n_test],
        "val": order[n_test : n_test + n_val],
        "train": order[n_test + n_val :],
    }
    counts = {}
    for split, indices in split_indices.items():
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for i, idx in enumerate(indices):
            patch = patches[int(idx)]
            np.savez_compressed(
                split_dir / f"patch_{i:05d}.npz",
                noisy=patch["noisy"].astype(np.float32),
                clean=patch["clean"].astype(np.float32),
                noise=patch["noise"].astype(np.float32),
                t0=np.array(patch["t0"], dtype=np.int32),
                x0=np.array(patch["x0"], dtype=np.int32),
            )
        counts[split] = len(indices)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare supervised Marmousi ground-roll patches.")
    parser.add_argument("--clean", type=Path, default=Path(r"D:\field_consistent_denoiser\data\marmousi\clean_seismic.npy"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"D:\datasets\marmousi\synthetic_ground_roll"))
    parser.add_argument("--patch-t", type=int, default=256)
    parser.add_argument("--patch-x", type=int, default=128)
    parser.add_argument("--stride-t", type=int, default=128)
    parser.add_argument("--stride-x", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--dx", type=float, default=10.0)
    parser.add_argument("--amplitude", type=float, default=0.8)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    args = parser.parse_args()

    if not args.clean.exists():
        raise FileNotFoundError(args.clean)
    clean = np.load(args.clean).astype(np.float32)
    if clean.ndim != 2:
        raise ValueError(f"Expected clean [T, N], got {clean.shape}")

    cfg = GroundRollConfig(dt=args.dt, dx=args.dx, amplitude=args.amplitude)
    noisy, noise = add_ground_roll(clean, cfg, seed=args.seed)
    patches = extract_patches(clean, noisy, noise, args.patch_t, args.patch_x, args.stride_t, args.stride_x)
    if not patches:
        raise RuntimeError("No patches generated; reduce patch size.")
    counts = save_split(patches, args.out_dir, args.seed, args.val_fraction, args.test_fraction)

    meta = {
        "clean": str(args.clean),
        "out_dir": str(args.out_dir),
        "shape": list(clean.shape),
        "patch_t": args.patch_t,
        "patch_x": args.patch_x,
        "stride_t": args.stride_t,
        "stride_x": args.stride_x,
        "seed": args.seed,
        "ground_roll": asdict(cfg),
        "counts": counts,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
