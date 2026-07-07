"""
Physics-aware self-supervised loss terms (P4.5 + P5).

All losses operate on the denoised output and/or noise residual.
None requires ground truth — compatible with self-supervised training.

  L_FK        : penalize residual ground-roll energy in FK cone
  L_deep      : depth-weighted L1 (heavier penalty in deep zone)
  L_coherence : penalize loss of lateral coherence after denoising
"""

import torch
import torch.nn.functional as F
import numpy as np


# ===================================================================
# L_FK — ground-roll cone energy upper bound
# ===================================================================

def compute_fk_loss(
    residual: torch.Tensor,
    dt: float = 0.004,
    dx: float = 25.0,
    f_low: float = 2.0,
    f_high: float = 25.0,
    k_min: float = 0.003,
) -> torch.Tensor:
    """
    Penalize FK energy in the ground-roll cone of the noise residual.

    residual: (B, 1, H, W) — predicted noise = input - denoised output
    Returns: scalar loss (mean FK energy in ground-roll region)
    """
    B, C, H, W = residual.shape
    device = residual.device

    # 2D FFT per sample
    losses = []
    for b in range(B):
        res_b = residual[b, 0]  # (H, W)
        fk = torch.fft.fft2(res_b)
        fk_s = torch.fft.fftshift(fk)
        mag = torch.abs(fk_s)             # amplitude, not dB

        # FK axes
        f_axis = torch.fft.fftshift(torch.fft.fftfreq(H, d=dt))
        k_axis = torch.fft.fftshift(torch.fft.fftfreq(W, d=dx))

        f_grid, k_grid = torch.meshgrid(f_axis, k_axis, indexing="ij")
        gr_mask = (torch.abs(f_grid) >= f_low) & (torch.abs(f_grid) <= f_high) \
                & (torch.abs(k_grid) >= k_min)

        if gr_mask.any():
            # Mean energy in ground-roll region, normalized by total energy
            gr_energy = mag[gr_mask].mean()
            total_energy = mag.mean() + 1e-10
            gr_normalized = gr_energy / total_energy
            # Soft upper bound: penalize when > 0.1 (10% of mean energy)
            losses.append(F.relu(gr_normalized - 0.1))

    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=device)


# ===================================================================
# L_deep — depth-weighted L1 (deep zone protection)
# ===================================================================

def compute_deep_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    deep_frac: float = 0.4,   # bottom 40% = deep zone
    deep_weight: float = 3.0,  # deep zone weight multiplier
) -> torch.Tensor:
    """
    L1 loss with higher weight in the deep (late-time) zone.

    pred:   (B, 1, H, W) — denoised output
    target: (B, 1, H, W) — target (from Noisier2Noise: the noisy input itself,
             or a differently-noised version)
    """
    B, C, H, W = pred.shape
    deep_start = int(H * (1.0 - deep_frac))

    # Per-pixel L1
    l1 = torch.abs(pred - target)  # (B, C, H, W)

    # Build time weights: 1.0 for shallow, deep_weight for deep
    weights = torch.ones(1, 1, H, 1, device=pred.device)
    weights[:, :, deep_start:, :] = deep_weight

    return (l1 * weights).mean()


# ===================================================================
# L_coherence — lateral coherence preservation
# ===================================================================

def compute_coherence_loss(
    pred: torch.Tensor,
    input_noisy: torch.Tensor,
    window: int = 5,
) -> torch.Tensor:
    """
    Penalize loss of lateral coherence after denoising.

    Idea: the input (noisy) has good lateral coherence in reflection zones.
    After denoising, reflection coherence should be preserved or improved,
    not degraded.  Penalize if denoised coherence < input coherence.

    pred:        (B, 1, H, W) — denoised output
    input_noisy: (B, 1, H, W) — original noisy input
    """
    B, C, H, W = pred.shape
    losses = []

    for b in range(B):
        pred_b = pred[b, 0]      # (H, W)
        noisy_b = input_noisy[b, 0]

        # Trace-to-trace correlation (approximate via conv)
        # Compute local coherence using sliding window correlation
        coh_pred = _batch_lateral_coherence(pred_b, window)
        coh_noisy = _batch_lateral_coherence(noisy_b, window)

        # Penalize if coherence decreased
        degradation = F.relu(coh_noisy - coh_pred)
        losses.append(degradation.mean())

    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=pred.device)


def _batch_lateral_coherence(x: torch.Tensor, window: int) -> torch.Tensor:
    """
    Mean trace-to-trace cross-correlation for a single 2D slice.

    Uses a vectorized approach: sliding windows over traces.
    Returns per-pixel coherence score (H, W-1).
    """
    H, W = x.shape
    hw = window // 2
    device = x.device

    # Pad time axis for sliding window
    x_pad = F.pad(x.unsqueeze(0).unsqueeze(0), (0, 0, hw, hw), mode="replicate")
    x_pad = x_pad.squeeze()  # (H+2hw, W)

    coh = torch.zeros(H, W - 1, device=device)
    for ix in range(W - 1):
        for it in range(hw, H + hw):
            t1 = x_pad[it-hw:it+hw+1, ix]
            t2 = x_pad[it-hw:it+hw+1, ix + 1]
            # Pearson correlation
            t1_c = t1 - t1.mean()
            t2_c = t2 - t2.mean()
            num = (t1_c * t2_c).sum()
            den = (t1_c.norm() * t2_c.norm() + 1e-10)
            coh[it-hw, ix] = num / den

    return coh


# ===================================================================
# Combined loss builder
# ===================================================================

def build_total_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    residual: torch.Tensor | None = None,
    input_noisy: torch.Tensor | None = None,
    lambda_fk: float = 0.0,
    lambda_deep: float = 0.0,
    lambda_coh: float = 0.0,
    deep_frac: float = 0.4,
    deep_weight: float = 3.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute total loss = L_recon + λ₁·L_FK + λ₂·L_deep + λ₃·L_coherence.

    Returns (total_loss, loss_components_dict) for logging.
    """
    l_recon = F.l1_loss(pred, target)
    components = {"L_recon": l_recon.item()}

    total = l_recon

    if lambda_fk > 0 and residual is not None:
        l_fk = compute_fk_loss(residual)
        total = total + lambda_fk * l_fk
        components["L_FK"] = l_fk.item()

    if lambda_deep > 0:
        l_deep = compute_deep_loss(pred, target, deep_frac, deep_weight)
        total = total + lambda_deep * l_deep
        components["L_deep"] = l_deep.item()

    if lambda_coh > 0 and input_noisy is not None:
        l_coh = compute_coherence_loss(pred, input_noisy)
        total = total + lambda_coh * l_coh
        components["L_coherence"] = l_coh.item()

    return total, components
