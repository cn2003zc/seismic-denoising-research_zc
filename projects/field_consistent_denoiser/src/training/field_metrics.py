"""
Field data evaluation metrics — no ground truth required.

All metrics operate on (input_noisy, denoised_output) pairs.
"""

import numpy as np
from numpy.fft import fft2, fftshift, fftfreq


def gr_suppression_ratio(pred: np.ndarray, inp: np.ndarray,
                          f_low=2.0, f_high=25.0, k_min=0.003,
                          dt=0.004, dx=25.0) -> float:
    """Ground-roll FK cone energy reduction (0-1, higher = better)."""
    def gr_energy(d):
        fk = np.abs(fftshift(fft2(d)))
        H, W = d.shape
        fa = fftshift(fftfreq(H, d=dt))
        ka = fftshift(fftfreq(W, d=dx))
        fg, kg = np.meshgrid(fa, ka, indexing="ij")
        gr = (abs(fg) >= f_low) & (abs(fg) <= f_high) & (abs(kg) >= k_min)
        return fk[gr].mean() if gr.any() else 0.0
    ei, eo = gr_energy(inp), gr_energy(pred)
    return float(max(0.0, min(1.0, 1.0 - eo / (ei + 1e-10)))) if ei > 1e-10 else 1.0


def reflection_preservation(pred: np.ndarray, inp: np.ndarray,
                             f_low=2.0, f_high=25.0, k_min=0.003,
                             dt=0.004, dx=25.0) -> float:
    """Non-ground-roll FK energy retention (0-1, higher = better)."""
    def non_gr_energy(d):
        fk = np.abs(fftshift(fft2(d)))
        H, W = d.shape
        fa = fftshift(fftfreq(H, d=dt))
        ka = fftshift(fftfreq(W, d=dx))
        fg, kg = np.meshgrid(fa, ka, indexing="ij")
        ngr = ~((abs(fg) >= f_low) & (abs(fg) <= f_high) & (abs(kg) >= k_min))
        return fk[ngr].mean() if ngr.any() else 0.0
    ei, eo = non_gr_energy(inp), non_gr_energy(pred)
    return float(max(0.0, min(1.0, eo / (ei + 1e-10)))) if ei > 1e-10 else 1.0


def semblance(data: np.ndarray, window: int = 5) -> float:
    """Mean trace-to-trace cross-correlation (higher = better coherence)."""
    H, W = data.shape
    hw = window // 2
    vals = []
    for i in range(W - 1):
        for it in range(hw, H - hw):
            t1, t2 = data[it-hw:it+hw+1, i], data[it-hw:it+hw+1, i+1]
            if np.std(t1) > 1e-6 and np.std(t2) > 1e-6:
                vals.append(np.corrcoef(t1, t2)[0, 1])
    return float(np.nanmean(vals)) if vals else 0.0


def residual_energy_ratio(residual: np.ndarray, inp: np.ndarray) -> float:
    """Residual energy / input energy (lower = more noise removed)."""
    return float(np.sum(residual**2) / (np.sum(inp**2) + 1e-10))


def energy_spectrum_similarity(pred: np.ndarray, inp: np.ndarray) -> float:
    """Correlation of power spectra (higher = better frequency preservation)."""
    spec_pred = np.abs(fftshift(fft2(pred)))
    spec_inp = np.abs(fftshift(fft2(inp)))
    return float(np.corrcoef(spec_pred.flatten(), spec_inp.flatten())[0, 1])


def evaluate_field_sample(pred: np.ndarray, inp: np.ndarray) -> dict:
    """All field metrics for a single (noisy_input, denoised) pair."""
    residual = inp - pred
    return {
        "GR_suppression": gr_suppression_ratio(pred, inp),
        "reflection_preservation": reflection_preservation(pred, inp),
        "semblance": semblance(pred),
        "residual_energy_ratio": residual_energy_ratio(residual, inp),
        "spectrum_similarity": energy_spectrum_similarity(pred, inp),
    }
