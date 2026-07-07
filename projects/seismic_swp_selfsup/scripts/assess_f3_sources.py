"""=== Support ===
Assess F3 data sources already available on this machine.

This script does not train. It checks whether the Terranubis F3 demo and the
previous field_consistent_denoiser preprocessing are suitable for this project.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def array_stats(path: Path, mmap: bool = False) -> dict[str, Any]:
    arr = np.load(path, mmap_mode="r" if mmap else None)
    finite = np.isfinite(arr)
    return {
        "path": str(path),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "finite_ratio": float(finite.mean()),
        "min": float(np.nanmin(arr)),
        "max": float(np.nanmax(arr)),
        "mean": float(np.nanmean(arr)),
        "std": float(np.nanstd(arr)),
    }


def inspect_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    out: dict[str, Any] = {"path": str(path), "keys": list(data.files)}
    for key in data.files:
        value = data[key]
        out[key] = {
            "shape": list(value.shape) if hasattr(value, "shape") else None,
            "dtype": str(value.dtype) if hasattr(value, "dtype") else str(type(value)),
        }
    return out


def assess(f3_demo_root: Path, fcd_root: Path, out_json: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "summary": {
            "f3_demo_root": str(f3_demo_root),
            "field_consistent_denoiser_root": str(fcd_root),
            "verdict": (
                "F3 Demo 2023 is a post-stack 3D field seismic interpretation dataset. "
                "It is reasonable for self-supervised field denoising / weak-reflection "
                "preservation experiments, but it is not a strict raw ground-roll "
                "attenuation benchmark because it is not shot-gather/pre-stack ground-roll data."
            ),
        }
    }

    sgy = f3_demo_root / "Rawdata" / "Seismic_data.sgy"
    report["f3_demo"] = {
        "segy_exists": sgy.exists(),
        "segy_path": str(sgy),
        "segy_size_gb": round(sgy.stat().st_size / 1e9, 3) if sgy.exists() else None,
        "survey_file_exists": (f3_demo_root / ".survey").exists(),
    }

    f3_data = fcd_root / "data" / "f3"
    inline_dir = f3_data / "inlines"
    inlines = sorted(inline_dir.glob("*.npy"))
    report["field_consistent_preprocessed"] = {
        "f3_data_exists": f3_data.exists(),
        "inline_dir": str(inline_dir),
        "n_inline_npy": len(inlines),
        "has_volume_npy": (f3_data / "volume.npy").exists(),
        "has_noise_bank": (f3_data / "noise_bank.npy").exists(),
    }
    if inlines:
        report["field_consistent_preprocessed"]["first_inline"] = array_stats(inlines[0])
        report["field_consistent_preprocessed"]["last_inline"] = array_stats(inlines[-1])
    if (f3_data / "noise_bank.npy").exists():
        report["field_consistent_preprocessed"]["noise_bank"] = array_stats(f3_data / "noise_bank.npy", mmap=True)
    if (f3_data / "volume.npy").exists():
        report["field_consistent_preprocessed"]["volume"] = array_stats(f3_data / "volume.npy", mmap=True)

    patch_root = fcd_root / "data" / "patches" / "f3_field"
    report["f3_field_patches"] = {
        split: len(list((patch_root / split).glob("*.npz"))) for split in ["train", "val", "test"]
    }
    first_patch = next((patch_root / "train").glob("*.npz"), None)
    if first_patch is not None:
        report["f3_field_patches"]["first_train_patch"] = inspect_npz(first_patch)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess available F3 data sources.")
    parser.add_argument("--f3-demo-root", type=Path, default=Path(r"D:\F3_Demo_2023"))
    parser.add_argument("--fcd-root", type=Path, default=Path(r"D:\field_consistent_denoiser"))
    parser.add_argument("--out-json", type=Path, default=Path("work/f3_assessment.json"))
    args = parser.parse_args()

    report = assess(args.f3_demo_root, args.fcd_root, args.out_json)
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(json.dumps(report["field_consistent_preprocessed"], indent=2, ensure_ascii=False))
    print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()

