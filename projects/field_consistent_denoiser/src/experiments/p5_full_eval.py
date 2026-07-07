"""
P5 — Final Model Validation.

After P4 (best Attention) and P4.5 (best Loss), the final model is:
  Best Attention + Best Loss → Noisier2Noise self-supervised training.

Experiments:
  1. Ground-roll suppression (FK cone energy reduction)
  2. Reflection preservation (non-GR region energy retention)
  3. GR leakage (residual profile GR energy)
  4. Deep reflection index (0-300 / 300-600 / 600+ ms)
  5. Lateral continuity (semblance / coherence)
  6. Robustness (different SNR / GR strength)
  7. Progressive Integration ablation (single-variable accumulation)
  8. Visual comparison (Input / FK / Pred / Residual)

Usage:
    python -m src.experiments.p5_full_eval --attention B --loss FULL --epochs 200
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.functional import l1_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


# ===================================================================
# Data
# ===================================================================

class N2NDataset(torch.utils.data.Dataset):
    """Noisier2Noise: add mild noise to create self-supervised training pair."""
    def __init__(self, patches: np.ndarray, noise_std: float = 0.05, seed: int = 42):
        self.patches = patches
        self.rng = np.random.default_rng(seed)
        self.noise_std = noise_std

    def __len__(self): return len(self.patches)

    def __getitem__(self, idx):
        p = self.patches[idx]
        p2 = p + self.rng.normal(0, self.noise_std, p.shape).astype(np.float32)
        return (torch.from_numpy(p2).float().unsqueeze(0),
                torch.from_numpy(p).float().unsqueeze(0))


def load_patches(name, split, n):
    d = PROJECT_ROOT / "data" / "patches" / name / split
    return np.stack([np.load(f)["amplitude"] for f in sorted(d.glob("*.npz"))[:n]])


# ===================================================================
# Evaluation metrics (imported from shared location — no duplication)
# ===================================================================

from src.training.field_metrics import (
    gr_suppression_ratio,
    reflection_preservation,
    semblance as lateral_coherence,
)

def psnr_full(pred, target):
    mse = np.mean((pred - target) ** 2)
    return float(20 * np.log10(1.0 / np.sqrt(mse))) if mse > 1e-10 else float("inf")

def zone_psnr(pred, target, time_frac_start, time_frac_end):
    """
    PSNR in a specific time fraction zone.

    Args:
        time_frac_start, time_frac_end: fractions of H (0=top, 1=bottom)
        e.g. shallow (0-300ms equivalent): start=0.0, end=0.3
             mid (300-600ms): start=0.3, end=0.6
             deep (600+ms): start=0.6, end=1.0
    """
    H = pred.shape[0]
    i0 = int(H * time_frac_start)
    i1 = int(H * time_frac_end)
    zone_p, zone_t = pred[i0:i1], target[i0:i1]
    mse = np.mean((zone_p - zone_t) ** 2)
    return float(20 * np.log10(1.0 / np.sqrt(mse))) if mse > 1e-10 else float("inf")


# ===================================================================
# Training + evaluation
# ===================================================================

def train_model(model, train_ds, val_ds, config, device):
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8)
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    from src.training.physics_losses import build_total_loss
    best_val = float("inf")

    for epoch in range(config["epochs"]):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                pred = model(x)
                residual = x - pred
                loss, _ = build_total_loss(pred, y, residual=residual, input_noisy=x,
                                           lambda_fk=config.get("lambda_fk", 0),
                                           lambda_deep=config.get("lambda_deep", 0),
                                           lambda_coh=config.get("lambda_coh", 0))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        model.eval()
        vloss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                vloss += l1_loss(model(x), y).item()
        vloss /= len(val_loader)
        if vloss < best_val:
            best_val = vloss
            # B13 fix: save full checkpoint (not just state_dict)
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val,
                "config": config,
            }, PROJECT_ROOT / "experiments" / "p5" / "best_model.pt")

        if epoch % 20 == 0:
            print(f"    Epoch {epoch+1}/{config['epochs']}: val_loss={vloss:.4f}")

    # Load best checkpoint
    ckpt = torch.load(PROJECT_ROOT / "experiments" / "p5" / "best_model.pt",
                       map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, best_val


def evaluate_all(model, test_noisy, test_clean, device):
    model.to(device).eval()
    metrics = {k: [] for k in ["GR_suppression", "reflection_preservation",
                                 "PSNR_shallow", "PSNR_mid", "PSNR_deep", "PSNR_full",
                                 "coherence"]}
    with torch.no_grad():
        for noisy_p, clean_p in zip(test_noisy, test_clean):
            x = torch.from_numpy(noisy_p).float().unsqueeze(0).unsqueeze(0).to(device)
            pred = model(x)[0, 0].cpu().numpy()
            metrics["GR_suppression"].append(gr_suppression_ratio(pred, noisy_p))
            metrics["reflection_preservation"].append(reflection_preservation(pred, noisy_p))
            metrics["PSNR_full"].append(psnr_full(pred, clean_p))
            # B6 fix: correct time-zone semantics
            # Shallow:  top 30%  (0-300ms equivalent)
            # Mid:      middle 30% (300-600ms)
            # Deep:     bottom 40% (600+ms)
            metrics["PSNR_shallow"].append(zone_psnr(pred, clean_p, 0.0, 0.3))
            metrics["PSNR_mid"].append(zone_psnr(pred, clean_p, 0.3, 0.6))
            metrics["PSNR_deep"].append(zone_psnr(pred, clean_p, 0.6, 1.0))
            metrics["coherence"].append(lateral_coherence(pred))

    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in metrics.items()}


# ===================================================================
# Progressive Integration ablation
# ===================================================================

def run_ablation(train_ds, val_ds, test_noisy, test_clean, device, config):
    """Progressive: baseline → +Attention → +L_FK → +L_deep → +L_coherence."""
    from src.models.restormer import create_restormer
    from src.models.field_prior_attention import build_candidate_model

    stages = [
        ("Baseline", create_restormer(in_channels=1, dim=48),
         {"epochs": config["epochs"], "lambda_fk": 0, "lambda_deep": 0, "lambda_coh": 0}),
    ]
    if config["attention"] != "baseline":
        stages.extend([
            ("+Attention", build_candidate_model(config["attention"], dim=48),
             {"epochs": config["epochs"], "lambda_fk": 0, "lambda_deep": 0, "lambda_coh": 0}),
            ("+L_FK", build_candidate_model(config["attention"], dim=48),
             {"epochs": config["epochs"], "lambda_fk": 0.1, "lambda_deep": 0, "lambda_coh": 0}),
            ("+L_deep", build_candidate_model(config["attention"], dim=48),
             {"epochs": config["epochs"], "lambda_fk": 0.1, "lambda_deep": 0.5, "lambda_coh": 0}),
            ("+L_coherence", build_candidate_model(config["attention"], dim=48),
             {"epochs": config["epochs"], "lambda_fk": 0.1, "lambda_deep": 0.5, "lambda_coh": 0.05}),
        ])

    curve = []
    for name, model, cfg in stages:
        print(f"\n  [{name}]")
        model, _ = train_model(model, train_ds, val_ds, cfg, device)
        e = evaluate_all(model, test_noisy, test_clean, device)
        e["stage"] = name
        curve.append(e)
        print(f"    PSNR_full={e['PSNR_full'][0]:.2f}, GR_sup={e['GR_suppression'][0]:.3f}, Deep={e['PSNR_deep'][0]:.2f}")

    # Plot
    names = [c["stage"] for c in curve]
    psnrs = [c["PSNR_full"][0] for c in curve]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(names, psnrs, "o-", markersize=8, linewidth=2, color="#2ca02c",
            markerfacecolor="white", markeredgewidth=1.5)
    ax.fill_between(range(len(names)), psnrs, alpha=0.1, color="#2ca02c")
    ax.set_ylabel("PSNR (dB)", fontsize=12)
    ax.set_title("Progressive Integration Curve", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    for i, (n, v) in enumerate(zip(names, psnrs)):
        ax.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 12),
                     ha="center", fontsize=9, fontweight="bold")
    fig.savefig(PROJECT_ROOT / "experiments" / "p5" / "progressive_integration.pdf",
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    return curve


# ===================================================================
# Main
# ===================================================================

def main():
    p = argparse.ArgumentParser(description="P5 — Final Model Validation")
    p.add_argument("--attention", default=None,
                   help="Best attention from P4 (A/B/C). Auto-detected if not set.")
    p.add_argument("--loss", default=None,
                   help="Best loss from P4.5. Auto-detected if not set.")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    # Auto-detect best attention from P4
    attention = args.attention
    if attention is None:
        p4_path = PROJECT_ROOT / "experiments" / "p4_screening" / "results.json"
        if p4_path.exists():
            p4 = json.loads(p4_path.read_text())
            baseline = p4.get("baseline", {}).get("composite_score", 0)
            viable = {k: v for k, v in p4.items()
                      if k != "baseline" and v.get("composite_score", 0) > baseline}
            if viable:
                attention = max(viable, key=lambda k: viable[k]["composite_score"])
                print(f"Auto-detected attention from P4: '{attention}'")
            else:
                print("ERROR: No candidate beat baseline in P4.")
                sys.exit(1)
        else:
            print("ERROR: P4 results not found. Run P4 first or pass --attention.")
            sys.exit(1)

    # Auto-detect best loss from P4.5
    loss = args.loss
    if loss is None:
        p45_path = PROJECT_ROOT / "experiments" / "p45_screening" / "results.json"
        if p45_path.exists():
            p45 = json.loads(p45_path.read_text())
            if p45:
                best = max(p45, key=lambda r: r["composite_score"])
                loss = best["loss_config"]
                print(f"Auto-detected loss from P4.5: '{loss}'")
        else:
            print("WARNING: P4.5 results not found. Using L_recon_only as fallback.")
            loss = "L_recon_only"

    output_dir = PROJECT_ROOT / "experiments" / "p5"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("P5 — FINAL MODEL VALIDATION")
    print(f"  Attention: {attention}, Loss: {loss}, Epochs: {args.epochs}")
    print(f"{'='*60}")

    # Data
    train_noisy = load_patches("marmousi_field", "train", 75)
    val_noisy = load_patches("marmousi_field", "val", 15)
    test_noisy = load_patches("marmousi_field", "test", 15)
    test_clean = load_patches("marmousi_clean", "test", 15)

    train_ds = N2NDataset(train_noisy)
    val_ds = N2NDataset(val_noisy)

    # Build final model.  If P4 found no viable attention candidate and the
    # user explicitly passes --attention baseline, keep a plain Restormer.
    if attention == "baseline":
        from src.models.restormer import create_restormer
        model = create_restormer(in_channels=1, dim=48)
    else:
        from src.models.field_prior_attention import build_candidate_model
        model = build_candidate_model(attention, dim=48)

    # Loss config
    loss_cfgs = {
        "L_recon_only": {"lambda_fk": 0, "lambda_deep": 0, "lambda_coh": 0},
        "+L_FK":       {"lambda_fk": 0.1, "lambda_deep": 0, "lambda_coh": 0},
        "+L_deep":     {"lambda_fk": 0, "lambda_deep": 0.5, "lambda_coh": 0},
        "+L_coherence": {"lambda_fk": 0, "lambda_deep": 0, "lambda_coh": 0.05},
        "+L_FK+L_deep": {"lambda_fk": 0.1, "lambda_deep": 0.5, "lambda_coh": 0},
        "FULL":        {"lambda_fk": 0.1, "lambda_deep": 0.5, "lambda_coh": 0.05},
    }
    lc = loss_cfgs.get(loss, loss_cfgs["FULL"])
    cfg = {"epochs": args.epochs, **lc}

    # Train final model
    print("\n[Final Model Training]")
    model, _ = train_model(model, train_ds, val_ds, cfg, args.device)

    # Evaluate
    print("\n[Final Model Evaluation]")
    results = evaluate_all(model, test_noisy, test_clean, args.device)
    for k, (mean, std) in results.items():
        print(f"  {k:25s}: {mean:.4f} ± {std:.4f}")

    # Progressive Integration ablation
    print("\n[Progressive Integration Ablation]")
    curve = run_ablation(train_ds, val_ds, test_noisy, test_clean, args.device,
                          {"epochs": args.epochs, "attention": attention})

    # Save
    all_results = {
        "config": {"attention": attention, "loss": loss, "epochs": args.epochs},
        "final_metrics": {k: {"mean": m, "std": s} for k, (m, s) in results.items()},
        "ablation": curve,
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=float)

    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    main()
