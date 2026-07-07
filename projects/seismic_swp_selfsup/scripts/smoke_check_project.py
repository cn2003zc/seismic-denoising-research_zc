r"""=== Support ===
Minimal smoke test for model + loss: builds random tensors, runs a single
forward pass, and prints the loss.  Does NOT read real data or train.

Usage (from project root):
    conda run -n d2l python scripts/smoke_check_project.py

Or with explicit PYTHONPATH:
    $env:PYTHONPATH="D:\seismic_swp_selfsup\src"
    conda run -n d2l python scripts/smoke_check_project.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is on sys.path so that `import seismic_swp.…` works.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch
from seismic_swp.model import SurfaceWaveRemovalNet
from seismic_swp.losses import SelfSupervisedSurfaceWaveLoss, SelfSupervisedLossConfig


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    # --- 1. model forward ---------------------------------------------------
    model = SurfaceWaveRemovalNet(in_ch=2, base_ch=16).to(device)
    model.train()
    x = torch.randn(2, 2, 128, 64, device=device)   # [B, 2, T, N]
    with torch.no_grad():
        out = model(x)
    clean = out["clean"]
    residual = out["residual"]
    print(f"input  shape = {tuple(x.shape)}")
    print(f"clean  shape = {tuple(clean.shape)}")
    print(f"residual shape = {tuple(residual.shape)}")
    # clean/residual are 1-channel; input is 2-channel (obs + mask)
    assert clean.shape == (x.shape[0], 1, x.shape[2], x.shape[3]), "clean shape mismatch"
    assert residual.shape == (x.shape[0], 1, x.shape[2], x.shape[3]), "residual shape mismatch"

    # --- 2. loss forward ----------------------------------------------------
    cfg = SelfSupervisedLossConfig(dt=0.004, dx=25.0,
                                   fmin=4.0, fmax=45.0, vmax=1200.0)
    loss_fn = SelfSupervisedSurfaceWaveLoss(cfg)
    observed = x[:, :1, :, :]                          # [B, 1, T, N]
    mask = torch.rand_like(observed) < 0.3             # random mask
    total, components = loss_fn(outputs=out,
                                observed=observed,
                                mask=mask)
    print(f"total loss = {total.item():.4f}")
    for k, v in components.items():
        print(f"  {k:20s} = {v.item():.4f}")

    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
