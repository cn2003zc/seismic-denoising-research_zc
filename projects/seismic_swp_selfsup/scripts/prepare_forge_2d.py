"""=== Support ===
Convert Utah FORGE 2D SEG-Y files to .npy [T, N] sections.

Supports both big-endian (standard) and little-endian (Utah FORGE)
byte order via auto-detection.
"""

from __future__ import annotations

import argparse
import json
import struct
import zipfile
from pathlib import Path

import numpy as np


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


def _read_segy_binary_header(data: bytes) -> dict:
    """Read key binary header fields, trying both endiannesses.

    Returns dict with: n_samples, dt_us, format_code, endian, n_traces.
    """
    bh = data[3200:3600]  # 400-byte binary header

    def read_field(offset_1indexed: int, endian: str) -> int:
        """Read 2-byte int16 at 1-indexed file offset."""
        rel = offset_1indexed - 3201
        return struct.unpack_from(f"{'<' if endian == 'little' else '>'}H", bh, rel)[0]

    # Try to detect endianness from format code.
    # SEG-Y format code 5 = IEEE float32. Valid codes are 1-8.
    fmt_be = read_field(3225, "big")
    fmt_le = read_field(3225, "little")

    if 1 <= fmt_le <= 8 and not (1 <= fmt_be <= 8):
        endian = "little"
    elif 1 <= fmt_be <= 8 and not (1 <= fmt_le <= 8):
        endian = "big"
    else:
        # Ambiguous — try both and pick the one with saner ns/dt values
        endian = "little"  # Utah FORGE default

    ns = read_field(3221, endian)
    dt_us = read_field(3217, endian)
    fmt_code = read_field(3225, endian)

    # Sanity: if ns still looks crazy, try the other endian
    if ns > 100000 or ns < 10:
        other = "big" if endian == "little" else "little"
        ns = read_field(3221, other)
        dt_us = read_field(3217, other)
        fmt_code = read_field(3225, other)
        endian = other

    return {"n_samples": ns, "dt_us": dt_us, "format_code": fmt_code, "endian": endian}


def read_segy_header(path: Path) -> dict:
    """Read only the SEG-Y textual+binary header for metadata checks."""
    with path.open("rb") as f:
        header = f.read(3600)
    return _read_segy_binary_header(header)


def segy_to_npy(path: Path, out_path: Path, max_traces: int | None = None) -> dict:
    """Read a SEG-Y file with auto-detected byte order and write .npy."""
    raw = path.read_bytes()
    file_size = len(raw)

    info = _read_segy_binary_header(raw)
    ns = info["n_samples"]
    dt_us = info["dt_us"]
    endian = info["endian"]
    fmt_code = info["format_code"]

    if fmt_code not in (5,):  # IEEE float32
        raise ValueError(f"Unsupported format code {fmt_code} in {path}")

    dt_s = float(dt_us) / 1_000_000.0 if dt_us > 0 else None

    # Each trace: 240-byte header + ns * 4 bytes (float32)
    trace_bytes = 240 + ns * 4
    data_start = 3600  # textual (3200) + binary (400)
    total_trace_data = file_size - data_start
    n_traces = total_trace_data // trace_bytes
    if max_traces is not None:
        n_traces = min(n_traces, max_traces)

    endian_char = "<" if endian == "little" else ">"
    arr = np.zeros((ns, n_traces), dtype=np.float32)

    for i in range(n_traces):
        offset = data_start + i * trace_bytes + 240  # skip trace header
        trace = np.frombuffer(raw, dtype=f"{endian_char}f4", count=ns, offset=offset)
        arr[:, i] = trace.astype(np.float32)

    # Drop dead traces
    finite_trace = np.isfinite(arr).all(axis=0) & (np.abs(arr).sum(axis=0) > 0)
    arr = arr[:, finite_trace]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, arr.astype(np.float32))
    return {
        "source": str(path),
        "output": str(out_path),
        "shape": list(arr.shape),
        "dt_s": dt_s,
        "endian": endian,
        "n_total_traces": n_traces,
        "kept_traces": int(finite_trace.sum()),
        "dropped_traces": int((~finite_trace).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Utah FORGE 2D .npy sections.")
    parser.add_argument("--zip", type=Path, default=Path(r"D:\datasets\utah_forge\raw\2D_seismic_data.zip"))
    parser.add_argument("--extract-dir", type=Path, default=Path(r"D:\datasets\utah_forge\extracted\2d"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"D:\datasets\utah_forge\processed_npy\2d"))
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-traces", type=int, default=None)
    args = parser.parse_args()

    extract_zip(args.zip, args.extract_dir)
    segy_files = sorted(args.extract_dir.rglob("*.sgy")) + sorted(args.extract_dir.rglob("*.segy"))
    # Only keep correlated shot gathers (raw field data).  Processed_Data
    # contains migrated/stacked sections in IBM float (format 1) that are
    # not suitable for ground-roll attenuation experiments.
    segy_files = [p for p in segy_files if "Correlated_Shot_Gathers" in str(p)]
    if args.max_files is not None:
        segy_files = segy_files[: args.max_files]
    if not segy_files:
        raise FileNotFoundError(f"No SEG-Y files found in {args.extract_dir}")

    records = []
    skipped = 0
    for i, path in enumerate(segy_files):
        out_path = args.out_dir / f"forge2d_{i:04d}_{path.stem}.npy"
        # Check if already processed (by stem match, index may differ across runs)
        existing = sorted(args.out_dir.glob(f"*_{path.stem}.npy")) if args.out_dir.exists() else []
        if existing:
            cached = np.load(existing[0], mmap_mode="r")
            header = read_segy_header(path)
            dt_s = float(header["dt_us"]) / 1_000_000.0 if header["dt_us"] > 0 else None
            records.append({
                "source": str(path), "output": str(existing[0]),
                "shape": list(cached.shape), "dt_s": dt_s,
                "endian": header["endian"], "n_total_traces": cached.shape[1],
                "kept_traces": cached.shape[1], "dropped_traces": 0,
            })
            print(f"[{i+1}/{len(segy_files)}] {path.name} -> {existing[0].name}  "
                  f"(cached)  shape={list(cached.shape)}  endian={header['endian']}  dt={dt_s}s")
            continue
        try:
            records.append(segy_to_npy(path, out_path, max_traces=args.max_traces))
        except ValueError as e:
            print(f"[SKIP] {path.name}: {e}")
            skipped += 1
            continue
        r = records[-1]
        print(f"[{i+1}/{len(segy_files)}] {path.name} -> {out_path.name}  "
              f"shape={r['shape']}  endian={r['endian']}  dt={r['dt_s']}s")

    if skipped:
        print(f"Skipped {skipped} file(s) with unsupported format.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump({"records": records}, f, indent=2, ensure_ascii=False)
    print(f"wrote {len(records)} sections to {args.out_dir}")


if __name__ == "__main__":
    main()
