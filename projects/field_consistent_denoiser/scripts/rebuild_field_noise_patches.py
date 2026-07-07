"""Rebuild marmousi_field patches using normalized patch-level field noise.

The old field-noise construction could inject raw F3 amplitudes with extremely
large scale. This script samples noise_bank patches per clean patch, normalizes
each sampled field-noise patch to target_std, and writes a traceable manifest.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def normalize_noise(noise: np.ndarray, target_std: float, eps: float = 1e-8) -> np.ndarray:
    noise = noise.astype(np.float32, copy=True)
    noise -= float(noise.mean())
    noise /= max(float(noise.std()), eps)
    noise *= target_std
    return noise.astype(np.float32)


def crop_or_resize_patch(noise: np.ndarray, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    nt_s, nx_s = noise.shape
    nt_t, nx_t = shape
    if nt_s >= nt_t and nx_s >= nx_t:
        i0 = int(rng.integers(0, nt_s - nt_t + 1))
        j0 = int(rng.integers(0, nx_s - nx_t + 1))
        return noise[i0 : i0 + nt_t, j0 : j0 + nx_t]
    out = np.zeros(shape, dtype=np.float32)
    out[: min(nt_s, nt_t), : min(nx_s, nx_t)] = noise[: min(nt_s, nt_t), : min(nx_s, nx_t)]
    return out


def load_clean(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    data = np.load(path, allow_pickle=True)
    clean = data["clean"] if "clean" in data.files else data["amplitude"]
    meta = {}
    if "meta" in data.files:
        try:
            meta = data["meta"].item() if data["meta"].shape == () else {"raw_meta": str(data["meta"])}
        except Exception:
            meta = {"raw_meta": "unreadable"}
    return clean.astype(np.float32), meta


def rebuild_split(
    clean_dir: Path,
    out_dir: Path,
    noise_bank: np.ndarray,
    target_std: float,
    seed: int,
    split: str,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    files = sorted(clean_dir.glob("*.npz"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.npz"):
        old.unlink()

    noise_stds = []
    clean_stds = []
    for i, path in enumerate(files):
        clean, meta = load_clean(path)
        idx = int(rng.integers(0, len(noise_bank)))
        raw_noise = crop_or_resize_patch(noise_bank[idx], clean.shape, rng)
        noise = normalize_noise(raw_noise, target_std=target_std)
        noisy = (clean + noise).astype(np.float32)
        clean_stds.append(float(clean.std()))
        noise_stds.append(float(noise.std()))
        meta = {
            **meta,
            "noise_type": "field_patch_normalized",
            "noise_source": "data/f3/noise_bank.npy",
            "noise_bank_index": idx,
            "target_noise_std": target_std,
            "seed": seed,
            "split": split,
            "source_clean_patch": str(path),
        }
        np.savez_compressed(
            out_dir / path.name,
            amplitude=noisy,
            noise=noise,
            clean=clean,
            meta=meta,
        )
    return {
        "split": split,
        "count": len(files),
        "clean_std_mean": float(np.mean(clean_stds)) if clean_stds else None,
        "noise_std_mean": float(np.mean(noise_stds)) if noise_stds else None,
    }


def update_manifest(manifest_path: Path, out_config: str, target_std: float, counts: list[dict[str, Any]]) -> None:
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    configs = list(manifest.get("configs", []))
    if out_config not in configs:
        configs.append(out_config)
    manifest["configs"] = configs
    manifest["field_noise_rebuild"] = {
        "out_config": out_config,
        "method": "patch_level_normalized_noise_bank_sampling",
        "target_noise_std": target_std,
        "counts": counts,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild normalized marmousi_field patches.")
    parser.add_argument("--clean-root", type=Path, default=Path("data/patches/marmousi_clean"))
    parser.add_argument("--noise-bank", type=Path, default=Path("data/f3/noise_bank.npy"))
    parser.add_argument("--out-root", type=Path, default=Path("data/patches/marmousi_field"))
    parser.add_argument("--out-config", type=str, default="marmousi_field")
    parser.add_argument("--target-std", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backup-existing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if not args.clean_root.exists():
        raise FileNotFoundError(args.clean_root)
    if not args.noise_bank.exists():
        raise FileNotFoundError(args.noise_bank)

    if args.out_root.exists() and args.backup_existing:
        backup = args.out_root.with_name(args.out_root.name + "_broken_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        shutil.move(str(args.out_root), str(backup))
        print(f"backed up existing {args.out_root} -> {backup}")

    noise_bank = np.load(args.noise_bank).astype(np.float32)
    if noise_bank.ndim != 3:
        raise ValueError(f"noise_bank must be [N, T, X], got {noise_bank.shape}")

    counts = []
    for split in ["train", "val", "test"]:
        counts.append(
            rebuild_split(
                clean_dir=args.clean_root / split,
                out_dir=args.out_root / split,
                noise_bank=noise_bank,
                target_std=args.target_std,
                seed=args.seed + {"train": 0, "val": 1000, "test": 2000}[split],
                split=split,
            )
        )

    update_manifest(args.out_root.parent / "manifest.json", args.out_config, args.target_std, counts)
    print(json.dumps({"out_root": str(args.out_root), "counts": counts}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
