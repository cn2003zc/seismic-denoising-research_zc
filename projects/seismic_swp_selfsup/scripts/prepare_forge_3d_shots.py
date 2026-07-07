"""=== Support ===
Convert a Utah FORGE 3D shot-gather ZIP to .npy [T, N] gathers.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from prepare_forge_2d import segy_to_npy


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / ".extracted"
    if marker.exists():
        print(f"[skip] already extracted: {out_dir}")
        return
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    marker.write_text("ok", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Utah FORGE 3D correlated shot gathers.")
    parser.add_argument("--zip", type=Path, default=Path(r"D:\datasets\utah_forge\raw\1-300c.zip"))
    parser.add_argument("--extract-dir", type=Path, default=Path(r"D:\datasets\utah_forge\extracted\3d_correlated_1_300"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"D:\datasets\utah_forge\processed_npy\3d_correlated_1_300"))
    parser.add_argument("--max-files", type=int, default=20)
    parser.add_argument("--max-traces", type=int, default=None)
    args = parser.parse_args()

    extract_zip(args.zip, args.extract_dir)
    segy_files = sorted(args.extract_dir.rglob("*.sgy")) + sorted(args.extract_dir.rglob("*.segy"))
    segy_files = segy_files[: args.max_files]
    if not segy_files:
        raise FileNotFoundError(f"No SEG-Y files found in {args.extract_dir}")

    records = []
    for i, path in enumerate(segy_files):
        out_path = args.out_dir / f"shot_{i:04d}_{path.stem}.npy"
        records.append(segy_to_npy(path, out_path, max_traces=args.max_traces))
        print(f"[{i+1}/{len(segy_files)}] {path.name} -> {out_path.name}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump({"records": records}, f, indent=2, ensure_ascii=False)
    print(f"wrote {len(records)} shot gathers to {args.out_dir}")


if __name__ == "__main__":
    main()

