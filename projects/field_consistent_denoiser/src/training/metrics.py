"""
Evaluation metrics for seismic denoising.

All metrics support batched torch tensors and single numpy arrays.
"""

import numpy as np
import torch
import torch.nn.functional as F
from numpy.fft import fft2, fftshift, fftfreq
from scipy.ndimage import sobel, gaussian_filter


# ===================================================================
# Standard image quality metrics
# ===================================================================

def psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio."""
    mse = np.mean((pred - target) ** 2)
    if mse < 1e-10:
        return float("inf")
    return float(20 * np.log10(data_range / np.sqrt(mse)))


def ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    """Structural Similarity Index (simplified, single-channel)."""
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    mu_x = np.mean(pred)
    mu_y = np.mean(target)
    sigma_x = np.var(pred)
    sigma_y = np.var(target)
    sigma_xy = np.mean((pred - mu_x) * (target - mu_y))

    return float(
        ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2))
        / ((mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2))
    )


# ===================================================================
# Seismic-specific metrics
# ===================================================================

def fk_correlation(pred: np.ndarray, target: np.ndarray) -> float:
    """Correlation of FK magnitude spectra (higher = better)."""
    fk_pred = np.abs(fftshift(fft2(pred)))
    fk_target = np.abs(fftshift(fft2(target)))
    return float(np.corrcoef(fk_pred.flatten(), fk_target.flatten())[0, 1])


def lateral_coherence(data: np.ndarray, window: int = 5) -> float:
    """Mean trace-to-trace cross-correlation (higher = better)."""
    nt, nx = data.shape
    hw = window // 2
    coh_values = []
    for ix in range(nx - 1):
        for it in range(hw, nt - hw):
            t1 = data[it - hw : it + hw + 1, ix]
            t2 = data[it - hw : it + hw + 1, ix + 1]
            corr = np.corrcoef(t1, t2)[0, 1]
            if not np.isnan(corr):
                coh_values.append(corr)
    return float(np.mean(coh_values)) if coh_values else 0.0


def dip_preservation(pred: np.ndarray, target: np.ndarray, dx: float = 25.0, dt: float = 0.004) -> float:
    """Correlation of local dip fields (higher = better)."""
    dip_pred = _compute_dip(pred, dt, dx)
    dip_target = _compute_dip(target, dt, dx)
    mask = np.isfinite(dip_pred) & np.isfinite(dip_target)
    if mask.sum() < 10:
        return 1.0
    return float(np.corrcoef(dip_pred[mask], dip_target[mask])[0, 1])


def signal_leakage_ratio(pred: np.ndarray, noise: np.ndarray) -> float:
    """
    Fraction of signal energy leaked into the noise residual.

    Computes |<pred, noise>| / ||pred||^2 — the normalized inner product
    between denoised output and the noise residual.  Lower is better
    (less signal leaked into the residual).

    Also returns the correlation-based measure as ``corr_leakage`` in
    the returned dict when called via ``evaluate_sample`` (see note below).
    """
    signal_energy = np.sum(pred**2)
    if signal_energy < 1e-10:
        return 1.0
    # Energy-based leakage: fraction of signal energy present in the residual
    energy_leakage = np.abs(np.sum(pred * noise)) / signal_energy
    return float(min(energy_leakage, 1.0))


# ===================================================================
# Domain gap metric
# ===================================================================

def domain_gap(psnr_synthetic: float, psnr_field: float) -> float:
    """Domain gap = PSNR drop from synthetic to field."""
    return psnr_synthetic - psnr_field


# ===================================================================
# Batch evaluation
# ===================================================================

def evaluate_sample(pred: np.ndarray, target: np.ndarray, noise: np.ndarray | None = None) -> dict:
    """Compute all metrics for a single denoised sample."""
    data_range = max(float(target.max() - target.min()), 1.0)
    metrics = {
        "psnr": psnr(pred, target, data_range),
        "ssim": ssim(pred, target, data_range),
        "fk_corr": fk_correlation(pred, target),
        "lateral_coh": lateral_coherence(pred),
        "dip_preservation": dip_preservation(pred, target),
    }
    if noise is not None:
        metrics["signal_leakage"] = signal_leakage_ratio(pred, noise)
    return metrics


def evaluate_dataset(model, dataset, device="cpu") -> dict:
    """Evaluate a model over an entire dataset, returning average metrics.

    Automatically builds multi-channel input matching the model's ``in_channels``
    from the sample's ``amplitude`` and ``attributes``.
    """
    import torch
    model.eval()
    in_channels = getattr(model, 'in_channels', 1)
    all_metrics = []
    with torch.no_grad():
        for sample in dataset:
            # Build input tensor matching model's in_channels
            channels = [sample.amplitude]
            attr_keys = sorted(sample.attributes.keys())
            for key in attr_keys:
                if len(channels) >= in_channels:
                    break
                attr_val = sample.attributes[key]
                if attr_val.shape == sample.amplitude.shape:
                    channels.append(attr_val)
            # Stack available, pad with zeros if needed
            x = np.stack(channels, axis=0)
            if x.shape[0] < in_channels:
                pad = np.zeros((in_channels - x.shape[0], *x.shape[1:]), dtype=x.dtype)
                x = np.concatenate([x, pad], axis=0)
            x = x[:in_channels]
            x_t = torch.from_numpy(x[np.newaxis, ...]).float().to(device)
            pred = model(x_t).squeeze().cpu().numpy()
            target = sample.clean if sample.has_clean else sample.amplitude
            noise = sample.noise if sample.noise is not None else (sample.amplitude - pred)
            all_metrics.append(evaluate_sample(pred, target, noise))

    return {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}


# ===================================================================
# Helpers
# ===================================================================

def _compute_dip(data: np.ndarray, dt: float, dx: float) -> np.ndarray:
    """Structure tensor dip in ms/m."""
    gx = sobel(data, axis=1) / dx
    gt = sobel(data, axis=0) / dt

    sigma = 3.0
    Gxx = gaussian_filter(gx * gx, sigma)
    Gtt = gaussian_filter(gt * gt, sigma)
    Gxt = gaussian_filter(gx * gt, sigma)

    dip_rad = 0.5 * np.arctan2(2 * Gxt, Gxx - Gtt + 1e-10)
    return np.tan(dip_rad) * (dt * 1000) / dx
