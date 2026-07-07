"""=== Support ===
Simple f-k baseline filter for field data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def load_2d(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"{path} must be [T, N], got {arr.shape}")
    return arr.astype(np.float32)


def fk_mask(shape: tuple[int, int], dt: float, dx: float, fmin: float, fmax: float, vmax: float) -> np.ndarray:
    nt, nx = shape
    freq = np.fft.fftfreq(nt, d=dt)
    wnum = np.fft.fftfreq(nx, d=dx)
    f, k = np.meshgrid(freq, wnum, indexing="ij")
    velocity = np.abs(f) / np.maximum(np.abs(k), 1e-8)
    return ((np.abs(f) >= fmin) & (np.abs(f) <= fmax) & (velocity <= vmax)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply a conservative f-k attenuation baseline.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--dx", type=float, default=25.0)
    parser.add_argument("--fmin", type=float, default=4.0)
    parser.add_argument("--fmax", type=float, default=45.0)
    parser.add_argument("--vmax", type=float, default=1200.0)
    parser.add_argument("--attenuation", type=float, default=0.7, help="0 keeps masked band, 1 removes it.")
    args = parser.parse_args()

    x = load_2d(args.input)
    mask = fk_mask(x.shape, args.dt, args.dx, args.fmin, args.fmax, args.vmax)
    spec = np.fft.fft2(x)
    clean = np.fft.ifft2(spec * (1.0 - args.attenuation * mask)).real.astype(np.float32)
    residual = (x - clean).astype(np.float32)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    np.save(args.out_dir / f"{stem}_fk_clean.npy", clean)
    np.save(args.out_dir / f"{stem}_fk_residual.npy", residual)
    print(f"wrote f-k baseline outputs to {args.out_dir}")


if __name__ == "__main__":
    main()

