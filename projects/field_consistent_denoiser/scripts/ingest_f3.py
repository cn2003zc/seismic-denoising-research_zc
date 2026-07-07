"""
One-click F3 Block ingestion pipeline.

After downloading F3 data (e.g. from TerraNubis), run:
    python scripts/ingest_f3.py --sgy "D:/F3_Demo_2023/Rawdata/Seismic_data.sgy"

This automatically:
  1. Reads SEG-Y trace headers to determine inline/crossline geometry
  2. Assembles the 3D volume and extracts 2D inline sections
  3. Extracts field noise bank via median-filter residual
  4. Generates field-noise Marmousi variant
  5. Builds F3 patch datasets (train/val/test)
  6. Runs Domain Gap Profiling: Synthetic vs Field
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def read_segy_geometry(sgy_path: Path) -> dict:
    import segyio
    print(f"Reading geometry from {sgy_path} ...")
    with segyio.open(str(sgy_path), "r", strict=False) as f:
        n_traces = f.tracecount
        n_samples = len(f.samples)
        dt = f.bin[segyio.BinField.Interval] / 1e6
        inlines, crosslines = [], []
        for i in range(n_traces):
            h = f.header[i]
            inlines.append(h[segyio.TraceField.INLINE_3D])
            crosslines.append(h[segyio.TraceField.CROSSLINE_3D])

    il_min, il_max = min(inlines), max(inlines)
    xl_min, xl_max = min(crosslines), max(crosslines)
    n_il = il_max - il_min + 1
    n_xl = xl_max - xl_min + 1

    print(f"  Traces={n_traces}, Samples={n_samples}, dt={dt}s")
    print(f"  Inlines: {il_min}–{il_max} ({n_il}), Crosslines: {xl_min}–{xl_max} ({n_xl})")
    return {"n_traces": n_traces, "n_samples": n_samples, "dt": dt,
            "il_min": il_min, "il_max": il_max, "n_il": n_il,
            "xl_min": xl_min, "xl_max": xl_max, "n_xl": n_xl,
            "inlines": np.array(inlines), "crosslines": np.array(crosslines)}


def sgy_to_volume_and_inlines(sgy_path: Path, geom: dict, output_dir: Path,
                              n_inlines: int | None = None):
    import segyio
    output_dir.mkdir(parents=True, exist_ok=True)
    vol_path = output_dir / "volume.npy"

    n_il, n_xl, nt = geom["n_il"], geom["n_xl"], geom["n_samples"]
    il_min, il_max = geom["il_min"], geom["il_max"]
    xl_min, xl_max = geom["xl_min"], geom["xl_max"]

    if vol_path.exists():
        print(f"  [skip] {vol_path} exists")
        volume = np.load(vol_path)
        il_indices = (np.random.default_rng(42).choice(n_il, min(n_inlines or n_il, n_il), replace=False)
                      if n_inlines else np.arange(n_il))
        il_indices = np.asarray(il_indices)
        il_indices.sort()
        return volume, [volume[i, :, :].T for i in il_indices]

    print(f"  Building trace map ({geom['n_traces']} traces) ...")
    with segyio.open(str(sgy_path), "r", strict=False) as f:
        trace_map = {}
        for i in range(geom["n_traces"]):
            h = f.header[i]
            trace_map[(h[segyio.TraceField.INLINE_3D], h[segyio.TraceField.CROSSLINE_3D])] = i

    volume = np.zeros((n_il, n_xl, nt), dtype=np.float32)
    print(f"  Reading volume ({n_il}×{n_xl}×{nt}) ...")
    with segyio.open(str(sgy_path), "r", strict=False) as f:
        for ii, il in enumerate(range(il_min, il_max + 1)):
            for jj, xl in enumerate(range(xl_min, xl_max + 1)):
                k = trace_map.get((il, xl))
                if k is not None:
                    volume[ii, jj, :] = f.trace[k]
            if (ii + 1) % 100 == 0:
                print(f"    {ii+1}/{n_il} inlines")

    np.save(vol_path, volume)
    print(f"  Saved → {vol_path}  ({volume.shape}, {volume.nbytes/1e9:.2f} GB)")

    il_indices = (np.random.default_rng(42).choice(n_il, min(n_inlines or n_il, n_il), replace=False)
                  if n_inlines else np.arange(n_il))
    il_indices = np.asarray(il_indices)
    il_indices.sort()
    inline_dir = output_dir / "inlines"
    inline_dir.mkdir(exist_ok=True)
    inlines = []
    for i in il_indices:
        sec = volume[i, :, :].T.astype(np.float32)
        np.save(inline_dir / f"inline_{il_min + i:04d}.npy", sec)
        inlines.append(sec)
    print(f"  {len(inlines)} inlines → {inline_dir}/")
    return volume, inlines


def extract_noise_bank(inlines: list, output_dir: Path, n_patches=300,
                       patch_size=(128, 128), seed=42):
    bank_path = output_dir / "noise_bank.npy"
    if bank_path.exists():
        print(f"  [skip] {bank_path} exists")
        return np.load(bank_path)

    from scipy.ndimage import median_filter
    rng = np.random.default_rng(seed)
    print(f"  Extracting noise from {len(inlines)} inlines ...")
    patches = []
    for sec in inlines:
        if len(patches) >= n_patches * 3:
            break
        noise = sec - median_filter(sec, size=(5, 5))
        pt, px = patch_size
        stride = max(pt // 2, 32)
        for it in range(0, sec.shape[0] - pt + 1, stride):
            for ix in range(0, sec.shape[1] - px + 1, stride):
                p = noise[it:it+pt, ix:ix+px]
                if np.std(p) > 1e-6:
                    patches.append(p)
                if len(patches) >= n_patches * 3:
                    break
            if len(patches) >= n_patches * 3:
                break

    idx = rng.choice(len(patches), min(n_patches, len(patches)), replace=False)
    bank = np.stack([patches[i] for i in idx])
    np.save(bank_path, bank)
    print(f"  Noise bank → {bank_path}  ({bank.shape})")
    return bank


def build_field_noisy_marmousi(noise_bank: np.ndarray, seed=42):
    from src.data.noise_utils import FieldNoiseGenerator
    clean = np.load(PROJECT_ROOT / "data" / "marmousi" / "clean_seismic.npy")
    out_dir = PROJECT_ROOT / "data" / "marmousi" / "noisy_variants"
    out_dir.mkdir(parents=True, exist_ok=True)
    noisy_path = out_dir / "field_extracted.npy"
    if noisy_path.exists():
        print(f"  [skip] {noisy_path} exists")
        return np.load(noisy_path)
    gen = FieldNoiseGenerator(noise_bank, seed=seed)
    fnoise = gen.generate(clean.shape)
    fnoisy = (clean + fnoise).astype(np.float32)
    np.save(noisy_path, fnoisy)
    np.save(out_dir / "field_extracted_noise.npy", fnoise)
    print(f"  Field-noise Marmousi → {noisy_path}")
    return fnoisy


def build_f3_patches(inlines: list, output_dir: Path, patch_size=(128, 128),
                     stride=64, max_train=500, max_val=100, max_test=100, seed=42):
    from src.data.build_dataset import extract_patches, save_patches
    rng = np.random.default_rng(seed)
    all_p = []
    for sec in inlines:
        all_p.extend(extract_patches(data=sec, patch_size=patch_size,
                      stride=stride, domain="field", survey="F3"))
    idx = rng.permutation(len(all_p))
    for name, ix in [("test", idx[:max_test]),
                      ("val", idx[max_test:max_test+max_val]),
                      ("train", idx[max_test+max_val:max_test+max_val+max_train])]:
        save_patches([all_p[i] for i in ix], output_dir / name)
    print(f"  F3 patches → {output_dir}/  (train={len(idx[max_test+max_val:max_test+max_val+max_train])}, val={max_val}, test={max_test})")


def run_profiling(output_dir: Path):
    from src.profiling.compare_domains import compare_domains
    from src.profiling.report_generator import generate_report
    from src.data.dataset import PatchDataset

    output_dir.mkdir(parents=True, exist_ok=True)
    def load_patches(pdir, n=50):
        files = sorted(Path(pdir).glob("*.npz"))[:n]
        return np.stack([np.load(f)["amplitude"] for f in files])

    syn = load_patches(PROJECT_ROOT / "data" / "patches" / "marmousi_clean" / "train")
    fld = load_patches(PROJECT_ROOT / "data" / "patches" / "f3_field" / "train")

    ds_syn = PatchDataset(patches=syn, survey="Marmousi", domain="synthetic")
    ds_fld = PatchDataset(patches=fld, survey="F3", domain="field")

    report = compare_domains(ds_syn, ds_fld, output_dir=str(output_dir), n_patches=40)
    generate_report(report, str(output_dir))
    print(f"\n  Synthetic vs F3 — Gap Index: {report.gap_index:.3f}")
    print(f"  {'>>> Significant gap — proceed to Phase 3' if report.gap_index > 0.3 else '>>> Low gap — check data quality'}")
    return report


def main():
    p = argparse.ArgumentParser(description="F3 Block ingestion")
    p.add_argument("--sgy", required=True, help="Path to F3 SEG-Y file")
    p.add_argument("--n-inlines", type=int, default=50, help="Inlines to process")
    p.add_argument("--n-noise", type=int, default=300, help="Noise patches")
    p.add_argument("--skip-profiling", action="store_true")
    args = p.parse_args()

    sgy_path = Path(args.sgy)
    if not sgy_path.exists():
        print(f"ERROR: {sgy_path} not found"); return

    data_dir = PROJECT_ROOT / "data" / "f3"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("STEP 1: SEG-Y → Volume + Inlines")
    print("=" * 60)
    geom = read_segy_geometry(sgy_path)
    _volume, inlines = sgy_to_volume_and_inlines(sgy_path, geom, data_dir, args.n_inlines)

    print("\n" + "=" * 60)
    print("STEP 2: Field Noise Bank")
    print("=" * 60)
    noise_bank = extract_noise_bank(inlines, data_dir, n_patches=args.n_noise)

    print("\n" + "=" * 60)
    print("STEP 3: Field-noise Marmousi")
    print("=" * 60)
    build_field_noisy_marmousi(noise_bank)

    print("\n" + "=" * 60)
    print("STEP 4: F3 Patch Datasets")
    print("=" * 60)
    build_f3_patches(inlines, PROJECT_ROOT / "data" / "patches" / "f3_field")

    if not args.skip_profiling:
        print("\n" + "=" * 60)
        print("STEP 5: Domain Gap Profiling")
        print("=" * 60)
        run_profiling(PROJECT_ROOT / "experiments" / "a0_profiling" / "results" / "synthetic_vs_f3")

    print("\n" + "=" * 60)
    print("F3 INGESTION COMPLETE — next: python scripts/run_all.py --phase 3")
    print("=" * 60)


if __name__ == "__main__":
    main()