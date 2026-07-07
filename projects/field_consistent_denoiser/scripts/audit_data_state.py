"""Audit current patch datasets before running experiments.

This script is intentionally read-only. It reports per-split statistics for
clean/noisy/noise arrays and writes a JSON report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def stats(arr: np.ndarray) -> dict[str, Any]:
    arr = arr.astype(np.float64, copy=False)
    return {
        "shape": list(arr.shape),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "finite_ratio": float(np.isfinite(arr).mean()),
    }


def inspect_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    out: dict[str, Any] = {"path": str(path), "keys": list(data.files)}
    for key in data.files:
        value = data[key]
        if hasattr(value, "shape") and value.dtype != object and value.ndim >= 1:
            out[key] = stats(value)
    if {"amplitude", "clean"}.issubset(data.files):
        diff = data["amplitude"].astype(np.float32) - data["clean"].astype(np.float32)
        out["amplitude_minus_clean"] = stats(diff)
        mse = float(np.mean(diff**2))
        peak = max(float(np.max(np.abs(data["clean"]))), 1e-8)
        out["noisy_clean_psnr"] = float(20.0 * np.log10(peak / np.sqrt(max(mse, 1e-8))))
    return out


def audit(root: Path, configs: list[str]) -> dict[str, Any]:
    report: dict[str, Any] = {"patch_root": str(root), "configs": {}}
    for cfg in configs:
        cfg_dir = root / cfg
        cfg_report: dict[str, Any] = {"exists": cfg_dir.exists(), "splits": {}}
        for split in ["train", "val", "test"]:
            split_dir = cfg_dir / split
            files = sorted(split_dir.glob("*.npz"))
            split_report: dict[str, Any] = {"count": len(files)}
            if files:
                split_report["first"] = inspect_npz(files[0])
                split_report["last"] = inspect_npz(files[-1])
            cfg_report["splits"][split] = split_report
        report["configs"][cfg] = cfg_report
    manifest = root / "manifest.json"
    report["manifest"] = {
        "exists": manifest.exists(),
        "path": str(manifest),
        "content": json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit field_consistent_denoiser patch data.")
    parser.add_argument("--patch-root", type=Path, default=Path("data/patches"))
    parser.add_argument("--out-json", type=Path, default=Path("experiments/data_audit/current_data_audit.json"))
    parser.add_argument(
        "--configs",
        nargs="*",
        default=["marmousi_clean", "marmousi_gaussian", "marmousi_mixed", "marmousi_field"],
    )
    args = parser.parse_args()

    report = audit(args.patch_root, args.configs)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["manifest"], indent=2, ensure_ascii=False))
    for cfg, cfg_report in report["configs"].items():
        print(f"{cfg}: exists={cfg_report['exists']}")
        for split, split_report in cfg_report["splits"].items():
            msg = f"  {split}: n={split_report['count']}"
            first = split_report.get("first")
            if first and "amplitude" in first:
                msg += f", amp_std={first['amplitude']['std']:.4g}"
            if first and "noise" in first:
                msg += f", noise_std={first['noise']['std']:.4g}"
            if first and "clean" in first:
                msg += f", clean_std={first['clean']['std']:.4g}"
            if first and "noisy_clean_psnr" in first:
                msg += f", psnr={first['noisy_clean_psnr']:.2f}"
            print(msg)
    print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
