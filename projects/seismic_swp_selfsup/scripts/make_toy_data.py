"""=== Support ===
Create tiny synthetic gathers for smoke tests.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def ricker(t: np.ndarray, f0: float) -> np.ndarray:
    a = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def make_gather(seed: int, n_time: int, n_trace: int, dt: float, dx: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_time, dtype=np.float32) * dt
    x = np.arange(n_trace, dtype=np.float32) * dx
    gather = np.zeros((n_time, n_trace), dtype=np.float32)

    for _ in range(5):
        t0 = rng.uniform(0.35, 0.95)
        slope = rng.uniform(-0.00008, 0.00008)
        amp = rng.uniform(0.15, 0.45)
        for ix, offset in enumerate(x - x.mean()):
            gather[:, ix] += amp * ricker(t - (t0 + slope * offset), f0=rng.uniform(18.0, 32.0))

    # Ground roll: low frequency, high energy, low apparent velocity, dispersive-looking packet.
    for velocity, freq, amp in [(420.0, 7.0, 1.1), (620.0, 11.0, 0.8)]:
        for ix, offset in enumerate(x):
            arrival = 0.12 + offset / velocity
            envelope = np.exp(-((t - arrival) ** 2) / (2.0 * 0.08**2))
            gather[:, ix] += amp * envelope * np.sin(2.0 * np.pi * freq * (t - arrival))

    deep = t[:, None] > 0.55
    gather += deep.astype(np.float32) * rng.normal(0.0, 0.035, size=gather.shape).astype(np.float32)
    gather += rng.normal(0.0, 0.02, size=gather.shape).astype(np.float32)
    return gather


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate toy seismic gathers for smoke testing.")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--num-files", type=int, default=6)
    parser.add_argument("--n-time", type=int, default=256)
    parser.add_argument("--n-trace", type=int, default=192)
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--dx", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(args.num_files):
        gather = make_gather(args.seed + i, args.n_time, args.n_trace, args.dt, args.dx)
        np.save(out_dir / f"toy_gather_{i:03d}.npy", gather)
    print(f"wrote {args.num_files} gathers to {out_dir}")


if __name__ == "__main__":
    main()

