"""
P4.5 — Physical Loss Screening.

Answers: which physics loss terms actually help?

Fixed: Restormer, Noisier2Noise, best Attention from P4.
Variable: L_FK / L_deep / L_coherence combinations.

Progressive testing (single loss first, then combine — not all permutations):
  L_recon only (baseline)
  + L_FK
  + L_deep
  + L_coherence
  + L_FK + L_deep
  + L_FK + L_deep + L_coherence (full)

Metrics: val_loss + FK suppression ratio + Deep Reflection coherence.
Selection: weighted composite score, not just val_loss.

Usage:
    python -m src.experiments.p45_loss_screening
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def load_patches(config_name: str, split: str, n: int) -> np.ndarray:
    pdir = PROJECT_ROOT / "data" / "patches" / config_name / split
    files = sorted(pdir.glob("*.npz"))[:n]
    return np.stack([np.load(f)["amplitude"] for f in files])


class SelfSupervisedDataset(torch.utils.data.Dataset):
    """Noisier2Noise dataset: add mild Gaussian noise for self-supervised pair."""
    def __init__(self, patches: np.ndarray, noise_std: float = 0.05, seed: int = 42):
        self.patches = patches
        self.rng = np.random.default_rng(seed)
        self.noise_std = noise_std

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        p = self.patches[idx]
        p_noisy = p + self.rng.normal(0, self.noise_std, p.shape).astype(np.float32)
        # N2N: input = patch + more noise, target = patch (original noisy)
        x = torch.from_numpy(p_noisy).float().unsqueeze(0)  # (1, H, W)
        y = torch.from_numpy(p).float().unsqueeze(0)        # (1, H, W)
        return x, y


# ---- Metrics (imported from shared location — no duplication) ----

from src.training.field_metrics import gr_suppression_ratio as compute_fk_suppression_ratio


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


def screen(
    best_attention_candidate: str = "baseline",
    noise_type: str = "marmousi_field",
    epochs: int = 40,
    dim: int = 48,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    output_dir = PROJECT_ROOT / "experiments" / "p45_screening"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"P4.5 LOSS SCREENING: {epochs} epochs")
    print(f"  Best attention: {best_attention_candidate}")
    print(f"  Noise: {noise_type}")
    print(f"{'='*60}")

    # Data
    train_noisy = load_patches(noise_type, "train", 60)
    val_noisy = load_patches(noise_type, "val", 15)

    train_ds = SelfSupervisedDataset(train_noisy)
    val_ds = SelfSupervisedDataset(val_noisy)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8)

    # Build model with best attention
    if best_attention_candidate == "baseline":
        from src.models.restormer import create_restormer
        model = create_restormer(in_channels=1, dim=dim)
    else:
        from src.models.field_prior_attention import build_candidate_model
        model = build_candidate_model(best_attention_candidate, dim=dim)

    # Loss configs to test (progressive, not all permutations)
    loss_configs = [
        {"name": "L_recon_only",    "lambda_fk": 0.0, "lambda_deep": 0.0, "lambda_coh": 0.0},
        {"name": "+L_FK",           "lambda_fk": 0.1, "lambda_deep": 0.0, "lambda_coh": 0.0},
        {"name": "+L_deep",         "lambda_fk": 0.0, "lambda_deep": 0.5, "lambda_coh": 0.0},
        {"name": "+L_coherence",    "lambda_fk": 0.0, "lambda_deep": 0.0, "lambda_coh": 0.05},
        {"name": "+L_FK+L_deep",    "lambda_fk": 0.1, "lambda_deep": 0.5, "lambda_coh": 0.0},
        {"name": "FULL",            "lambda_fk": 0.1, "lambda_deep": 0.5, "lambda_coh": 0.05},
    ]

    results = []

    for lc in loss_configs:
        print(f"\n  Loss config: {lc['name']}")
        print(f"    lambda_fk={lc['lambda_fk']}, lambda_deep={lc['lambda_deep']}, lambda_coh={lc['lambda_coh']}")

        # Re-create model (clean, no dead code)
        if best_attention_candidate == "baseline":
            from src.models.restormer import create_restormer
            model_copy = create_restormer(in_channels=1, dim=dim)
        else:
            from src.models.field_prior_attention import build_candidate_model
            model_copy = build_candidate_model(best_attention_candidate, dim=dim)
        model_copy.to(device)

        import torch.optim as optim
        from src.training.physics_losses import build_total_loss

        # B7 fix: training parity with P4 Trainer
        optimizer = optim.AdamW(model_copy.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        use_amp = device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val = float("inf")
        for epoch in range(epochs):
            model_copy.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model_copy(x)
                    residual = x - pred
                    total_loss, comps = build_total_loss(
                        pred, y, residual=residual, input_noisy=x,
                        lambda_fk=lc["lambda_fk"], lambda_deep=lc["lambda_deep"],
                        lambda_coh=lc["lambda_coh"],
                    )
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model_copy.parameters(), max_norm=0.5)
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            # Validate (L_recon only — fair comparison)
            model_copy.eval()
            val_total = 0.0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    pred = model_copy(x)
                    val_total += torch.nn.functional.l1_loss(pred, y).item()
            val_loss = val_total / len(val_loader)

            if val_loss < best_val:
                best_val = val_loss

        # Evaluate on val set: composite score
        model_copy.eval()
        fk_scores = []
        deep_coh_scores = []
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model_copy(x)
                val_losses.append(torch.nn.functional.l1_loss(pred, y).item())
                for i in range(x.shape[0]):
                    pred_np = pred[i, 0].cpu().numpy()
                    inp_np = x[i, 0].cpu().numpy()
                    fk_scores.append(compute_fk_suppression_ratio(pred_np, inp_np))
                    deep_coh_scores.append(compute_deep_coherence(pred_np))

        avg_val = np.mean(val_losses)
        avg_fk = np.mean(fk_scores)
        avg_coh = np.mean(deep_coh_scores)
        # Composite: 0.4*val + 0.3*fk + 0.3*deep_coh
        # Lower val_loss is better, higher fk is better, higher deep_coh is better
        composite = 0.4 * (1.0 - avg_val / 10.0) + 0.3 * avg_fk + 0.3 * avg_coh

        r = {
            "loss_config": lc["name"],
            "val_loss": avg_val,
            "fk_suppression": avg_fk,
            "deep_coherence": avg_coh,
            "composite_score": composite,
        }
        results.append(r)
        print(f"    val_loss={avg_val:.4f}, fk_sup={avg_fk:.3f}, deep_coh={avg_coh:.3f}, composite={composite:.3f}")

    # Summary
    print(f"\n{'='*60}")
    print("P4.5 RESULTS (ranked by composite score)")
    print(f"{'='*60}")
    results.sort(key=lambda r: r["composite_score"], reverse=True)
    for i, r in enumerate(results):
        marker = "★ BEST" if i == 0 else ""
        print(f"  {r['loss_config']:<20s}  composite={r['composite_score']:.3f}  "
              f"val={r['val_loss']:.4f}  fk={r['fk_suppression']:.3f}  coh={r['deep_coherence']:.3f}  {marker}")

    best = results[0]
    print(f"\n  → P5 will use: Attention={best_attention_candidate}, Loss={best['loss_config']}")

    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="P4.5 — Physics Loss Screening")
    p.add_argument("--attention", type=str, default=None,
                   help="Best attention from P4 (A/B/C). Auto-detected from P4 results if not set.")
    p.add_argument("--noise", type=str, default="marmousi_field")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--dim", type=int, default=48)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    # Auto-detect best attention from P4 results
    attention = args.attention
    if attention is None:
        p4_results = PROJECT_ROOT / "experiments" / "p4_screening" / "results.json"
        if p4_results.exists():
            p4 = json.loads(p4_results.read_text())
            baseline = p4.get("baseline", {}).get("composite_score", 0)
            viable = {k: v for k, v in p4.items()
                      if k != "baseline" and v.get("composite_score", 0) > baseline}
            if viable:
                attention = max(viable, key=lambda k: viable[k]["composite_score"])
                print(f"Auto-detected best attention from P4: '{attention}' "
                      f"(composite={viable[attention]['composite_score']:.4f})")
            else:
                print("ERROR: No candidate beat baseline in P4. Cannot proceed to P4.5.")
                print("Run P4 screening first, or pass --attention manually.")
                sys.exit(1)
        else:
            print("ERROR: P4 results not found and --attention not specified.")
            print(f"Expected: {p4_results}")
            sys.exit(1)

    screen(best_attention_candidate=attention, noise_type=args.noise,
           epochs=args.epochs, dim=args.dim, device=args.device)
