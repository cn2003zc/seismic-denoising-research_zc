"""=== Support ===
Assess downloaded Utah FORGE archives and extracted SEG-Y files.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any


def zip_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    segy = [n for n in names if n.lower().endswith((".sgy", ".segy"))]
    return {
        "exists": True,
        "path": str(path),
        "size_gb": round(path.stat().st_size / 1e9, 3),
        "n_files": len(names),
        "n_segy": len(segy),
        "first_segy": segy[:5],
    }


def segy_info(path: Path) -> dict[str, Any]:
    import numpy as np
    import segyio

    with segyio.open(str(path), "r", ignore_geometry=True, strict=False) as f:
        trace0 = f.trace[0]
        dt_us = int(f.bin[segyio.BinField.Interval])
        return {
            "path": str(path),
            "tracecount": int(f.tracecount),
            "samples": int(len(f.samples)),
            "sample_start": float(f.samples[0]),
            "sample_end": float(f.samples[-1]),
            "dt_s": float(dt_us) / 1_000_000.0 if dt_us > 0 else None,
            "first_trace_min": float(np.min(trace0)),
            "first_trace_max": float(np.max(trace0)),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess Utah FORGE local files.")
    parser.add_argument("--raw-dir", type=Path, default=Path(r"D:\datasets\utah_forge\raw"))
    parser.add_argument("--extracted-dir", type=Path, default=Path(r"D:\datasets\utah_forge\extracted"))
    parser.add_argument("--out-json", type=Path, default=Path("work/forge_assessment.json"))
    args = parser.parse_args()

    report: dict[str, Any] = {
        "raw_dir": str(args.raw_dir),
        "extracted_dir": str(args.extracted_dir),
        "archives": {},
        "extracted_segy_examples": [],
    }
    for name in ["2D-and-3D-Files-List.xls", "2D_seismic_data.zip", "Navigation.zip", "Velocity.zip", "1-300c.zip"]:
        path = args.raw_dir / name
        if path.suffix.lower() == ".zip":
            report["archives"][name] = zip_info(path)
        else:
            report["archives"][name] = {
                "exists": path.exists(),
                "path": str(path),
                "size_kb": round(path.stat().st_size / 1024.0, 2) if path.exists() else None,
            }

    segy_files = sorted(args.extracted_dir.rglob("*.sgy")) + sorted(args.extracted_dir.rglob("*.segy"))
    for path in segy_files[:5]:
        try:
            report["extracted_segy_examples"].append(segy_info(path))
        except Exception as exc:  # noqa: BLE001 - report bad file but keep assessing.
            report["extracted_segy_examples"].append({"path": str(path), "error": str(exc)})

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

