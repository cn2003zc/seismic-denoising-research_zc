"""=== Support ===
Create QC figures for seismic denoising predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_2d(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"{path} must be [T, N] or [1, T, N], got {arr.shape}")
    return arr.astype(np.float32)


def fk_spectrum(x: np.ndarray) -> np.ndarray:
    spec = np.fft.fftshift(np.fft.fft2(x))
    return np.log1p(np.abs(spec)).astype(np.float32)


def percentile_clip(x: np.ndarray, pct: float = 99.0) -> float:
    return max(float(np.percentile(np.abs(x), pct)), 1e-8)


def plot_section(ax, x: np.ndarray, title: str) -> None:
    vmax = percentile_clip(x)
    ax.imshow(x, cmap="gray", aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("Trace")
    ax.set_ylabel("Time sample")


def plot_wiggles(ax, sections: dict[str, np.ndarray], traces: list[int]) -> None:
    for label, x in sections.items():
        trace = np.mean([x[:, min(max(t, 0), x.shape[1] - 1)] for t in traces], axis=0)
        trace = trace / max(float(np.percentile(np.abs(trace), 99.0)), 1e-8)
        ax.plot(trace + len(ax.lines) * 2.0, np.arange(x.shape[0]), label=label)
    ax.invert_yaxis()
    ax.set_title("Selected wiggle traces")
    ax.set_xlabel("Normalized amplitude")
    ax.set_ylabel("Time sample")
    ax.legend()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create QC figures for input/clean/residual arrays.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--residual", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--deep-start-frac", type=float, default=0.55)
    parser.add_argument("--traces", type=int, nargs="*", default=None)
    args = parser.parse_args()

    observed = load_2d(args.input)
    clean = load_2d(args.clean)
    residual = load_2d(args.residual)
    if observed.shape != clean.shape or observed.shape != residual.shape:
        raise ValueError(f"Shape mismatch: input={observed.shape}, clean={clean.shape}, residual={residual.shape}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    deep_start = int(round(observed.shape[0] * args.deep_start_frac))
    traces = args.traces or [observed.shape[1] // 4, observed.shape[1] // 2, 3 * observed.shape[1] // 4]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    plot_section(axes[0, 0], observed, "Input")
    plot_section(axes[0, 1], clean, "Predicted clean")
    plot_section(axes[0, 2], residual, "Residual")
    plot_section(axes[1, 0], fk_spectrum(observed), "Input f-k spectrum")
    plot_section(axes[1, 1], fk_spectrum(clean), "Clean f-k spectrum")
    plot_section(axes[1, 2], fk_spectrum(residual), "Residual f-k spectrum")
    fig.savefig(args.out_dir / "qc_panel.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    plot_section(axes[0], observed[deep_start:], "Input deep window")
    plot_section(axes[1], clean[deep_start:], "Clean deep window")
    plot_section(axes[2], residual[deep_start:], "Residual deep window")
    fig.savefig(args.out_dir / "deep_zoom.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    plot_wiggles(ax, {"input": observed, "clean": clean, "residual": residual}, traces)
    fig.savefig(args.out_dir / "wiggles.png", dpi=180)
    plt.close(fig)

    print(f"wrote QC figures to {args.out_dir}")


if __name__ == "__main__":
    main()

