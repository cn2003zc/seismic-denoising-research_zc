"""
P4 Method Exploration: Screen wavefield-prior injection candidates.

Three candidates (A: Attention Bias, B: Attention Mask, C: FiLM Modulation)
are compared at small scale (40 epochs, dim=48) against a Restormer baseline.

Purpose: identify which injection mechanism shows promise — NOT to get final
PSNR numbers.  Any candidate that fails to beat baseline at 40 epochs is
likely not worth pursuing at 200 epochs.

Selection uses COMPOSITE SCORE (not just val_loss):
    Score = 0.4 × (1 - val_loss/10) + 0.3 × FK_suppression + 0.3 × Deep_coherence

GO①: At least one candidate's composite score > Baseline's composite score.

Usage:
    python -m src.experiments.p4_screening --noise marmousi_field --epochs 40
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


# ===================================================================
# Reproducibility
# ===================================================================

def set_global_seed(seed: int = 42):
    """Fix all random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ===================================================================
# Metrics (imported from shared location, no duplication)
# ===================================================================

from src.training.field_metrics import gr_suppression_ratio as _gr_suppression_ratio

def compute_fk_suppression(pred: np.ndarray, inp: np.ndarray) -> float:
    """Ground-roll FK cone energy reduction (0-1, higher = better)."""
    return _gr_suppression_ratio(pred, inp)


def compute_deep_coherence(data: np.ndarray, window: int = 5) -> float:
    """Mean trace-to-trace correlation in bottom 40% (deep zone)."""
    H = data.shape[0]
    deep_start = int(H * 0.6)
    deep = data[deep_start:, :]
    if deep.shape[1] < 2:
        return 0.0
    vals = []
    for i in range(deep.shape[1] - 1):
        t1, t2 = deep[:, i], deep[:, i + 1]
        if np.std(t1) > 1e-6 and np.std(t2) > 1e-6:
            c = np.corrcoef(t1, t2)[0, 1]
            if not np.isnan(c):
                vals.append(c)
    return float(np.mean(vals)) if vals else 0.0


# ===================================================================
# Data loading
# ===================================================================

def load_patches(config_name: str, split: str, n: int) -> np.ndarray:
    pdir = PROJECT_ROOT / "data" / "patches" / config_name / split
    files = sorted(pdir.glob("*.npz"))[:n]
    return np.stack([np.load(f)["amplitude"] for f in files])


# ===================================================================
# Main screening
# ===================================================================

def screen(
    candidates: list[str] = ["baseline", "A", "B", "C"],
    noise_type: str = "marmousi_field",
    epochs: int = 40,
    dim: int = 48,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    print(f"\n{'='*60}")
    print(f"P4 SCREENING: {epochs} epochs, dim={dim}, noise={noise_type}, seed={seed}")
    print(f"{'='*60}")

    # ---- Seed control (B9 fix) ----
    set_global_seed(seed)

    # ---- Data ----
    train_noisy = load_patches(noise_type, "train", 60)
    train_clean = load_patches("marmousi_clean", "train", 60)
    val_noisy = load_patches(noise_type, "val", 15)
    val_clean = load_patches("marmousi_clean", "val", 15)

    results = {}

    for cand in candidates:
        print(f"\n{'─'*60}")
        print(f"  Candidate: {cand}")
        print(f"{'─'*60}")

        # Re-seed before each candidate for identical initialization conditions
        set_global_seed(seed)

        if cand == "baseline":
            from src.models.restormer import create_restormer
            model = create_restormer(in_channels=1, dim=dim)
        else:
            from src.models.field_prior_attention import build_candidate_model
            model = build_candidate_model(cand, dim=dim)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Params: {n_params:,}")

        from src.training.trainer import DenoisingDataset
        train_ds = DenoisingDataset(train_noisy, train_clean)
        val_ds = DenoisingDataset(val_noisy, val_clean)

        # DataLoader with fixed generator for reproducibility
        g = torch.Generator()
        g.manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=8, shuffle=True,
                                  generator=g, worker_init_fn=lambda _: set_global_seed(seed))
        val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

        log_dir = PROJECT_ROOT / "experiments" / "p4_screening" / cand
        cfg = {"name": f"p4_{cand}", "epochs": epochs, "batch_size": 8,
               "lr": 1e-4, "log_dir": str(log_dir), "seed": seed}

        from src.training.trainer import Trainer
        trainer = Trainer(model, train_loader, val_loader, cfg, device=device)
        trainer.train(epochs=epochs)
        trainer.load_best()
        model = trainer.model
        model.eval()

        # ---- Compute composite score on val set (B2 fix) ----
        fk_scores = []
        deep_coh_scores = []
        val_losses = []

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                pred = model(x)
                val_losses.append(
                    torch.nn.functional.l1_loss(pred, y.to(device)).item()
                )
                for i in range(x.shape[0]):
                    pred_np = pred[i, 0].cpu().numpy()
                    inp_np = x[i, 0].cpu().numpy()
                    fk_scores.append(compute_fk_suppression(pred_np, inp_np))
                    deep_coh_scores.append(compute_deep_coherence(pred_np))

        avg_val_loss = float(np.mean(val_losses))
        avg_fk_sup = float(np.mean(fk_scores))
        avg_deep_coh = float(np.mean(deep_coh_scores))

        # Composite score: higher = better (B2 fix)
        composite = 0.4 * (1.0 - avg_val_loss / 10.0) + 0.3 * avg_fk_sup + 0.3 * avg_deep_coh

        results[cand] = {
            "best_val_loss": trainer.best_val_loss,
            "best_epoch": trainer.best_epoch,
            "params": n_params,
            "val_loss": avg_val_loss,
            "fk_suppression": avg_fk_sup,
            "deep_coherence": avg_deep_coh,
            "composite_score": composite,
        }
        print(f"  val_loss={avg_val_loss:.4f}, fk_sup={avg_fk_sup:.3f}, "
              f"deep_coh={avg_deep_coh:.3f}, composite={composite:.3f}")

    # ---- Summary ----
    print(f"\n{'='*60}")
    print("P4 SCREENING RESULTS (ranked by composite score)")
    print(f"{'='*60}")
    header = f"{'Candidate':<12s} {'composite':>10s} {'val_loss':>10s} {'fk_sup':>8s} {'deep_coh':>10s} {'params':>10s}"
    print(header)
    print("-" * len(header))
    sorted_results = sorted(results.items(), key=lambda kv: kv[1]["composite_score"], reverse=True)
    for cand, r in sorted_results:
        print(f"{cand:<12s} {r['composite_score']:>10.4f} {r['val_loss']:>10.4f} "
              f"{r['fk_suppression']:>8.3f} {r['deep_coherence']:>10.3f} {r['params']:>10,}")

    # ---- GO① Decision ----
    baseline = results.get("baseline", {})
    baseline_composite = baseline.get("composite_score", 0.0)
    viable = {k: v for k, v in results.items()
              if k != "baseline" and v["composite_score"] > baseline_composite}

    print(f"\n  Baseline composite: {baseline_composite:.4f}")
    if viable:
        best = max(viable, key=lambda k: viable[k]["composite_score"])
        print(f"  Viable candidates (composite > baseline): {list(viable.keys())}")
        print(f"  → GO① PASSED: Advance '{best}' to P4.5 (composite={viable[best]['composite_score']:.4f})")
    else:
        print(f"  No candidate beat baseline composite score.")
        print(f"  → GO① FAILED: Reconsider injection design before P4.5.")

    # Save results
    output_dir = PROJECT_ROOT / "experiments" / "p4_screening"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P4 supervised screening for prior-injection candidates.")
    parser.add_argument("--noise", type=str, default="marmousi_field",
                        help="Patch config under data/patches. Default uses rebuilt field noise.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--dim", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    screen(noise_type=args.noise, epochs=args.epochs, dim=args.dim, seed=args.seed, device=args.device)
