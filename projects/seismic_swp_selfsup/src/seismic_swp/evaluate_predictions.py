"""=== Support ===
Evaluate denoising predictions with supervised or field-only metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


EPS = 1e-8


def load_2d(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"{path} must be [T, N] or [1, T, N], got {arr.shape}")
    return arr.astype(np.float32)


def fk_mask(shape: tuple[int, int], dt: float, dx: float, fmin: float, fmax: float, vmax: float) -> np.ndarray:
    nt, nx = shape
    freq = np.fft.fftfreq(nt, d=dt)
    wnum = np.fft.fftfreq(nx, d=dx)
    f, k = np.meshgrid(freq, wnum, indexing="ij")
    apparent_velocity = np.abs(f) / np.maximum(np.abs(k), EPS)
    return ((np.abs(f) >= fmin) & (np.abs(f) <= fmax) & (apparent_velocity <= vmax)).astype(np.float32)


def band_energy(x: np.ndarray, mask: np.ndarray) -> float:
    spec = np.abs(np.fft.fft2(x))
    return float((spec * mask).sum() / max(float(mask.sum()), EPS))


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    peak = max(float(np.max(np.abs(target))), EPS)
    return float(20.0 * np.log10(peak / np.sqrt(max(mse, EPS))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate clean/residual predictions.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--residual", type=Path, required=True)
    parser.add_argument("--target", type=Path, default=None, help="Optional clean reference for synthetic data.")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--dx", type=float, default=25.0)
    parser.add_argument("--fmin", type=float, default=4.0)
    parser.add_argument("--fmax", type=float, default=45.0)
    parser.add_argument("--vmax", type=float, default=1200.0)
    parser.add_argument("--deep-start-frac", type=float, default=0.55)
    args = parser.parse_args()

    observed = load_2d(args.input)
    clean = load_2d(args.clean)
    residual = load_2d(args.residual)
    if observed.shape != clean.shape or observed.shape != residual.shape:
        raise ValueError("Input, clean, and residual must have the same shape.")

    mask = fk_mask(observed.shape, args.dt, args.dx, args.fmin, args.fmax, args.vmax)
    inv_mask = 1.0 - mask
    input_fk = band_energy(observed, mask)
    clean_fk = band_energy(clean, mask)
    input_ref = band_energy(observed, inv_mask)
    clean_ref_delta = band_energy(clean - observed, inv_mask)
    residual_ref = band_energy(residual, inv_mask)
    residual_all = float(np.abs(np.fft.fft2(residual)).mean())

    deep_start = int(round(observed.shape[0] * args.deep_start_frac))
    metrics = {
        "input": str(args.input),
        "clean": str(args.clean),
        "residual": str(args.residual),
        "shape": list(observed.shape),
        "fk_suppression_ratio": float((input_fk - clean_fk) / max(input_fk, EPS)),
        "reflection_preservation_ratio": float(1.0 - clean_ref_delta / max(input_ref, EPS)),
        "residual_reflection_leakage_ratio": float(residual_ref / max(residual_all, EPS)),
        "deep_energy_input": float(np.mean(observed[deep_start:] ** 2)),
        "deep_energy_clean": float(np.mean(clean[deep_start:] ** 2)),
        "deep_energy_ratio": float(np.mean(clean[deep_start:] ** 2) / max(float(np.mean(observed[deep_start:] ** 2)), EPS)),
    }

    if args.target is not None:
        target = load_2d(args.target)
        if target.shape != clean.shape:
            raise ValueError("Target shape must match prediction shape.")
        metrics.update(
            {
                "mae": float(np.mean(np.abs(clean - target))),
                "mse": float(np.mean((clean - target) ** 2)),
                "psnr": psnr(clean, target),
                "deep_mae": float(np.mean(np.abs(clean[deep_start:] - target[deep_start:]))),
                "deep_psnr": psnr(clean[deep_start:], target[deep_start:]),
            }
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

