"""
Phase 3 Validation Experiment: 3×4 factorial design.

Factor A — Noise Type (3 levels):
  A1: Gaussian noise
  A2: Mixed noise (Gaussian + linear events + spikes)
  A3: Field-extracted noise (from GR patches or F3 noise bank)

Factor B — Input Representation (4 levels):
  B1: Amplitude only
  B2: Amplitude + FK spectrum
  B3: Amplitude + Local Dip
  B4: Amplitude + FK + Dip

Fixed architecture: Restormer (same backbone across all 12 conditions).

Output:
  - 12 trained models with metrics
  - Two-way ANOVA on Domain Gap metric
  - Interaction plot (A×B)
  - CSV summary table

Usage:
    python -m src.experiments.run_validation
"""

import json
import os
import random
import sys
import time
from itertools import product
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def set_global_seed(seed: int = 42):
    """Fix all random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from src.data.transforms import ComputeFK, ComputeDip
from src.models.restormer import create_restormer
from src.training.trainer import DenoisingDataset, Trainer
from src.training.metrics import evaluate_sample, domain_gap
from torch.utils.data import DataLoader


# ===================================================================
# Config generation
# ===================================================================

def build_experiment_configs(output_dir: Path, n_replicates: int = 3) -> list[dict]:
    """Generate all experiment configs with replicates for ANOVA.

    12 unique conditions × n_replicates = 12 * 3 = 36 runs.
    Replicates share the same noise × representation setting but use different
    random seeds, providing the within-cell variance needed for valid F-tests.
    """
    noise_types = ["gaussian", "mixed", "field"]
    repr_types = ["amplitude", "amplitude_fk", "amplitude_dip", "amplitude_fkdip"]
    base_seeds = [42, 123, 789][:n_replicates]

    configs = []
    for noise, repr_ in product(noise_types, repr_types):
        in_channels = {"amplitude": 1, "amplitude_fk": 2, "amplitude_dip": 2, "amplitude_fkdip": 3}[repr_]
        for rep, seed in enumerate(base_seeds):
            name = f"{noise}_{repr_}_rep{rep}"
            configs.append({
                "name": name,
                "noise_type": noise,
                "input_repr": repr_,
                "in_channels": in_channels,
                "out_channels": 1,
                "dim": 48,
                "epochs": 200,
                "batch_size": 16,
                "lr": 1e-4,
                "seed": seed,
                "replicate": rep,
                "log_dir": str(output_dir / name),
            })
    return configs


# ===================================================================
# Data preparation
# ===================================================================

def load_all_patches() -> dict[str, dict]:
    """Load clean and noisy patches for all noise types."""
    patches_dir = PROJECT_ROOT / "data" / "patches"

    def load_split(config_name: str, split: str, n: int = 75) -> np.ndarray:
        pdir = patches_dir / config_name / split
        files = sorted(pdir.glob("*.npz"))[:n]
        return np.stack([np.load(f)["amplitude"] for f in files])

    data = {}
    # All noise types now use the same patch-directory loading path
    for noise in ["marmousi_gaussian", "marmousi_mixed", "marmousi_field"]:
        pdir = patches_dir / noise
        if not pdir.exists():
            print(f"  Warning: {noise} patches not found at {pdir}, skipping")
            continue
        try:
            data[noise] = {
                "train_noisy": load_split(noise, "train", 75),
                "train_clean": load_split("marmousi_clean", "train", 75),
                "val_noisy": load_split(noise, "val", 15),
                "val_clean": load_split("marmousi_clean", "val", 15),
                "test_noisy": load_split(noise, "test", 15),
                "test_clean": load_split("marmousi_clean", "test", 15),
            }
            print(f"  Loaded {noise}: {data[noise]['train_noisy'].shape[0]} train patches")
        except Exception as e:
            print(f"  Warning: could not load {noise}: {e}")

    return data


def compute_attribute(patches: np.ndarray, attr_name: str) -> np.ndarray:
    """Compute FK or Dip attribute for a batch of patches."""
    from src.data.seismic_sample import SeismicSample
    result = []
    for p in patches:
        sample = SeismicSample(amplitude=p)
        if attr_name == "fk":
            sample = ComputeFK()(sample)
            result.append(sample.attributes["fk"])
        elif attr_name == "dip":
            sample = ComputeDip()(sample)
            result.append(sample.attributes["dip"])
    return np.stack(result, axis=0)


# ===================================================================
# Main experiment
# ===================================================================

def run_experiments(
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    skip_existing: bool = True,
):
    output_dir = PROJECT_ROOT / "experiments" / "a_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(42)

    # ---- Load data --------------------------------------------------------
    print("\n" + "=" * 60)
    print("PHASE 3: Validation Experiment (3×4 Factorial)")
    print("=" * 60)
    print("\nLoading patches...")
    all_data = load_all_patches()
    print(f"  Available noise types: {list(all_data.keys())}")

    # ---- Build configs ----------------------------------------------------
    configs = build_experiment_configs(output_dir)
    print(f"\nExperiment matrix: {len(configs)} conditions")
    for c in configs:
        print(f"  {c['name']:30s}  in_ch={c['in_channels']}")

    # ---- Run each experiment ----------------------------------------------
    results = []
    noise_map = {"gaussian": "marmousi_gaussian", "mixed": "marmousi_mixed", "field": "marmousi_field"}

    for cfg in configs:
        print(f"\n{'─'*60}")
        print(f"  {cfg['name']}")
        print(f"{'─'*60}")

        # Set seed for this specific experiment (independent reproducibility)
        seed = cfg.get("seed", 42)
        set_global_seed(seed)
        print(f"  seed={seed}")

        # Check if already run
        result_path = Path(cfg["log_dir"]) / "results.json"
        if skip_existing and result_path.exists():
            try:
                with open(result_path) as f:
                    r = json.load(f)
                if "psnr_synthetic" not in r:
                    raise ValueError("Incomplete results file")
                results.append(r)
                print(f"  [skip] Already completed — PSNR_syn={r.get('psnr_synthetic', 'N/A')}")
                continue
            except (json.JSONDecodeError, ValueError) as e:
                print(f"  [warn] Corrupt/incomplete result file, re-running: {e}")

        # Get data
        data_key = noise_map.get(cfg["noise_type"])
        if data_key is None or data_key not in all_data:
            print(f"  [skip] No data for noise type '{cfg['noise_type']}'")
            continue
        data = all_data[data_key]

        # Prepare multi-channel input
        train_noisy = data["train_noisy"]
        val_noisy = data["val_noisy"]
        train_clean = data["train_clean"]
        val_clean = data["val_clean"]

        train_attrs: dict[str, np.ndarray] = {}
        val_attrs: dict[str, np.ndarray] = {}
        if "fk" in cfg["input_repr"]:
            train_attrs["fk"] = compute_attribute(train_noisy, "fk")
            val_attrs["fk"] = compute_attribute(val_noisy, "fk")
        if "dip" in cfg["input_repr"]:
            train_attrs["dip"] = compute_attribute(train_noisy, "dip")
            val_attrs["dip"] = compute_attribute(val_noisy, "dip")

        # Build datasets
        train_ds = DenoisingDataset(train_noisy, train_clean, train_attrs)
        val_ds = DenoisingDataset(val_noisy, val_clean, val_attrs)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, pin_memory=True)

        # Create model
        model = create_restormer(in_channels=cfg["in_channels"], dim=cfg["dim"])
        trainer = Trainer(model, train_loader, val_loader, cfg, device=device)
        trainer.train(epochs=cfg["epochs"])
        trainer.load_best()
        model = trainer.model

        # Evaluate on synthetic test set
        test_noisy = data["test_noisy"]
        test_clean = data["test_clean"]
        syn_metrics = _evaluate_model(model, test_noisy, test_clean, cfg, device)

        # Save result
        r = {
            "config": cfg,
            "seed": cfg.get("seed", 42),
            "psnr_synthetic": syn_metrics["psnr"],
            "ssim_synthetic": syn_metrics["ssim"],
            "fk_corr_synthetic": syn_metrics["fk_corr"],
            "best_val_loss": trainer.best_val_loss,
            "best_epoch": trainer.best_epoch,
        }
        with open(result_path, "w") as f:
            json.dump(r, f, indent=2, default=float)
        results.append(r)

    # ---- Save all results -------------------------------------------------
    with open(output_dir / "all_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    # ---- Statistical analysis ---------------------------------------------
    _run_anova(results, output_dir)

    print(f"\n{'='*60}")
    print(f"VALIDATION EXPERIMENT COMPLETE")
    print(f"{'='*60}")
    print(f"Results: {output_dir / 'all_results.json'}")
    return results


def _evaluate_model(model, noisy, clean, cfg, device) -> dict:
    """Evaluate model on a test set."""
    import torch
    model.eval()
    all_metrics = []
    # Build attribute list
    attr_keys = []
    if "fk" in cfg["input_repr"]:
        attr_keys.append("fk")
    if "dip" in cfg["input_repr"]:
        attr_keys.append("dip")

    with torch.no_grad():
        for i in range(len(noisy)):
            channels = [noisy[i]]
            if "fk" in cfg["input_repr"]:
                channels.append(compute_attribute(noisy[i:i+1], "fk")[0])
            if "dip" in cfg["input_repr"]:
                channels.append(compute_attribute(noisy[i:i+1], "dip")[0])

            x = torch.from_numpy(np.stack(channels, axis=0)).float().unsqueeze(0).to(device)
            pred = model(x).squeeze().cpu().numpy()
            all_metrics.append(evaluate_sample(pred, clean[i]))

    return {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}


def _run_anova(results: list[dict], output_dir: Path):
    """Two-way ANOVA on PSNR (Noise Type × Input Representation)."""
    try:
        from scipy import stats as sp_stats
    except ImportError:
        print("  scipy not available — skipping ANOVA")
        return

    noise_levels = ["gaussian", "mixed", "field"]
    repr_levels = ["amplitude", "amplitude_fk", "amplitude_dip", "amplitude_fkdip"]

    # Build data matrix
    groups = {}
    for r in results:
        nt = r["config"]["noise_type"]
        ir = r["config"]["input_repr"]
        if nt not in noise_levels or ir not in repr_levels:
            continue
        groups.setdefault(nt, {}).setdefault(ir, []).append(r.get("psnr_synthetic", 0.0))

    # Summary table
    print(f"\n{'='*60}")
    print("RESULTS MATRIX (PSNR on Synthetic Test Set)")
    print(f"{'='*60}")
    header = f"{'Noise \\ Repr':<20s}"
    for rl in repr_levels:
        header += f"  {rl:>12s}"
    print(header)
    print("-" * len(header))
    for nt in noise_levels:
        row = f"{nt:<20s}"
        for rl in repr_levels:
            vals = groups.get(nt, {}).get(rl, [])
            if vals:
                row += f"  {np.mean(vals):>8.2f}+-{np.std(vals):.2f}"
            else:
                row += "        N/A     "
        print(row)

    # Two-way ANOVA (Type II via linear model)
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import ols

        data_rows = []
        for r in results:
            data_rows.append({
                "noise": r["config"]["noise_type"],
                "repr": r["config"]["input_repr"],
                "psnr": r.get("psnr_synthetic", 0.0),
            })

        import pandas as pd
        df = pd.DataFrame(data_rows)
        model = ols("psnr ~ C(noise) + C(repr) + C(noise):C(repr)", data=df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)

        print(f"\n{'='*60}")
        print("TWO-WAY ANOVA (Type II)")
        print(f"{'='*60}")
        print(anova_table.to_string())

        # Save
        anova_path = output_dir / "anova_results.csv"
        anova_table.to_csv(anova_path)
        print(f"\nANOVA results saved to {anova_path}")

    except ImportError:
        # Fallback: manual F-test
        print("\n  statsmodels not available — using scipy-only fallback")
        data_matrix = []
        for nt in noise_levels:
            row_data = []
            for rl in repr_levels:
                v = groups.get(nt, {}).get(rl)
                if v is not None:
                    row_data.append(v)
            if row_data:
                data_matrix.append(row_data)

        if data_matrix and all(len(r) == len(data_matrix[0]) for r in data_matrix):
            data_array = np.array(data_matrix)
            f_stat, p_value = sp_stats.f_oneway(*data_array)
            print(f"  One-way ANOVA (Noise Type): F={f_stat:.4f}, p={p_value:.4e}")
            print(f"  (Two-way requires statsmodels for interaction term)")

    # Save results matrix
    matrix_data = []
    for nt in noise_levels:
        for rl in repr_levels:
            v = groups.get(nt, {}).get(rl)
            if v is not None:
                matrix_data.append({"noise": nt, "repr": rl, "psnr": v})
    with open(output_dir / "results_matrix.json", "w") as f:
        json.dump({"matrix": matrix_data}, f, indent=2)


if __name__ == "__main__":
    run_experiments()
