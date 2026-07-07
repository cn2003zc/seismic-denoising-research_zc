"""=== Support ===
Run inference and save clean/residual numpy arrays.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .baseline_models import build_model
from .data import per_trace_normalize
from .utils import load_checkpoint, resolve_device


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict clean gather and removed residual from a checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help=".npy gather with shape [T, N] or [1, T, N].")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    model = build_model(cfg.get("model_variant", "full"), in_ch=2, base_ch=cfg["base_ch"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    arr = np.load(args.input).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Input must be [T, N] or [1, T, N], got {arr.shape}")
    observed = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    observed = per_trace_normalize(observed).to(device)
    mask = torch.zeros_like(observed)
    model_input = torch.cat([observed, mask], dim=1)

    with torch.no_grad():
        outputs = model(model_input)
    clean = outputs["clean"].squeeze().cpu().numpy()
    residual = outputs["residual"].squeeze().cpu().numpy()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem
    np.save(out_dir / f"{stem}_clean.npy", clean)
    np.save(out_dir / f"{stem}_residual.npy", residual)
    print(f"saved clean/residual arrays to {out_dir}")


if __name__ == "__main__":
    main()
