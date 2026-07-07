"""
Noise extraction, generation, and injection utilities.

Provides three noise generators:
  - GaussianNoiseGenerator: white gaussian
  - MixedNoiseGenerator:   gaussian + linear events + spikes
  - FieldNoiseGenerator:   extracted from field data residual
"""

import os
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.fft import fft, fftfreq, fft2, fftshift
from scipy.ndimage import gaussian_filter, median_filter, sobel
from scipy.signal import hilbert


# ===================================================================
# Gaussian noise
# ===================================================================

class GaussianNoiseGenerator:
    """White Gaussian noise with configurable std."""

    def __init__(self, std: float = 0.1, seed: int = 42):
        self.std = std
        self.rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, ...]) -> np.ndarray:
        return self.rng.normal(0, self.std, shape).astype(np.float32)


# ===================================================================
# Mixed noise (Gaussian + linear events + spikes)
# ===================================================================

class MixedNoiseGenerator:
    """
    Realistic mixed noise: gaussian background + linear events (simplified
    ground-roll) + sparse spike noise.
    """

    def __init__(
        self,
        gaussian_std: float = 0.05,
        n_linear_events: int = 2,
        linear_amplitude: tuple[float, float] = (0.1, 0.3),
        spike_rate: float = 0.001,
        spike_amplitude: float = 0.5,
        seed: int = 42,
    ):
        self.gaussian_std = gaussian_std
        self.n_linear_events = n_linear_events
        self.linear_amplitude = linear_amplitude
        self.spike_rate = spike_rate
        self.spike_amplitude = spike_amplitude
        self.rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, int]) -> np.ndarray:
        nt, nx = shape
        noise = np.zeros((nt, nx), dtype=np.float32)

        # (a) Gaussian background
        noise += self.rng.normal(0, self.gaussian_std, shape).astype(np.float32)

        # (b) Linear events (vectorized over traces)
        dt_sample = 0.004  # assumed
        t_coords = np.arange(nt)[:, np.newaxis]   # (nt, 1)
        x_coords = np.arange(nx)[np.newaxis, :]    # (1, nx)

        for _ in range(self.n_linear_events):
            amp = self.rng.uniform(*self.linear_amplitude)
            apparent_velocity = self.rng.uniform(400, 1200)  # m/s
            dx_sample = 25.0   # assumed
            slope = dt_sample / (apparent_velocity / dx_sample)
            slope = slope * 0.001
            t0 = self.rng.integers(0, nt)
            sigma_t = self.rng.integers(3, 10)
            dominant_f = self.rng.uniform(8, 20)  # Hz
            phase = self.rng.uniform(0, 2 * np.pi)

            it_centers = (t0 + slope * x_coords * 100) % nt
            it_centers = np.clip(it_centers.astype(int), sigma_t, nt - sigma_t - 1)

            t_rel = t_coords - it_centers
            envelope = np.exp(-0.5 * (t_rel / sigma_t) ** 2)
            wavelet = envelope * np.cos(2 * np.pi * dominant_f * t_coords * dt_sample + phase)
            noise += amp * wavelet

        # (c) Sparse spikes
        spike_mask = self.rng.random(shape) < self.spike_rate
        n_spikes = spike_mask.sum()
        if n_spikes > 0:
            noise[spike_mask] += self.spike_amplitude * self.rng.normal(0, 1, n_spikes).astype(np.float32)

        return noise.astype(np.float32)


# ===================================================================
# Field noise extraction
# ===================================================================

class FieldNoiseExtractor:
    """
    Extract noise from field seismic data using structure-oriented filtering.

    The idea: apply a dip-steered median filter to separate signal from
    noise.  The residual (original - filtered) approximates the noise
    component.  Extracted noise patches are stored in a noise bank for
    later sampling.
    """

    def __init__(
        self,
        filter_size: int = 5,
        smooth_sigma: float = 3.0,
        seed: int = 42,
    ):
        self.filter_size = filter_size
        self.smooth_sigma = smooth_sigma
        self.rng = np.random.default_rng(seed)

    def extract_noise_residual(self, data: np.ndarray) -> np.ndarray:
        """
        Estimate noise as the residual after structure-oriented filtering.

        Parameters
        ----------
        data : np.ndarray, shape (nt, nx)
            Field seismic amplitude.

        Returns
        -------
        noise : np.ndarray, shape (nt, nx)
            Estimated noise component.
        """
        # Structure-oriented (dip-steered) median filter
        filtered = self._dip_steered_median_filter(data)
        noise = data - filtered
        return noise.astype(np.float32)

    def _dip_steered_median_filter(self, data: np.ndarray) -> np.ndarray:
        """Simplified dip-steered median filter.

        .. note::
            This is an O(nt * nx * filter_size) operation.  For large
            volumes (e.g. 1024×2000), expect runtime of several minutes
            to hours.  Progress is printed every 10% of traces.
        """
        import time
        nt, nx = data.shape

        # Estimate local dip via structure tensor
        gx = sobel(data, axis=1)
        gt = sobel(data, axis=0)
        Gxx = gaussian_filter(gx * gx, self.smooth_sigma)
        Gtt = gaussian_filter(gt * gt, self.smooth_sigma)
        Gxt = gaussian_filter(gx * gt, self.smooth_sigma)

        dip_rad = 0.5 * np.arctan2(2 * Gxt, Gxx - Gtt + 1e-10)
        dip_samples = np.tan(dip_rad)  # sample shift per trace (no attenuation)

        # Filter along dip direction
        filtered = np.zeros_like(data)
        half_fs = self.filter_size // 2
        report_interval = max(1, nt // 10)
        t_start = time.time()

        for it in range(nt):
            if it > 0 and it % report_interval == 0:
                elapsed = time.time() - t_start
                progress = it / nt
                eta = elapsed / progress - elapsed
                print(f"    dip filter: {it}/{nt} ({progress*100:.0f}%), "
                      f"elapsed={elapsed:.0f}s, ETA={eta:.0f}s")

            for ix in range(nx):
                neighborhood = []
                for jx in range(max(0, ix - half_fs), min(nx, ix + half_fs + 1)):
                    shift = int(dip_samples[it, ix] * (jx - ix))
                    jt = it + shift
                    if 0 <= jt < nt:
                        neighborhood.append(data[jt, jx])
                if neighborhood:
                    filtered[it, ix] = np.median(neighborhood)

        return filtered

    def build_noise_bank(
        self,
        data: np.ndarray,
        patch_size: tuple[int, int] = (128, 128),
        stride: int = 64,
        n_patches: int = 200,
    ) -> np.ndarray:
        """
        Extract noise patches and build a noise bank.

        Returns
        -------
        noise_bank : np.ndarray, shape (n_patches, *patch_size)
        """
        print(f"Extracting noise from field data ({data.shape})...")
        nt, nx = data.shape
        pt, px = patch_size
        # Memory estimate
        est_patches = ((nt - pt + 1) // stride) * ((nx - px + 1) // stride)
        est_memory = est_patches * pt * px * 4  # float32
        print(f"  Estimated patches: ~{est_patches}, ~{est_memory/1e6:.0f} MB if all kept")

        noise_field = self.extract_noise_residual(data)

        # Extract patches
        patches = []

        for it in range(0, nt - pt + 1, stride):
            for ix in range(0, nx - px + 1, stride):
                patch = noise_field[it:it+pt, ix:ix+px]
                # Only keep patches with significant energy
                if np.std(patch) > 1e-6:
                    patches.append(patch)

        # Sample n_patches randomly
        if len(patches) > n_patches:
            indices = self.rng.choice(len(patches), n_patches, replace=False)
            patches = [patches[i] for i in indices]

        noise_bank = np.stack(patches, axis=0)
        print(f"  noise bank: {noise_bank.shape}, "
              f"energy range: [{noise_bank.min():.3f}, {noise_bank.max():.3f}]")
        return noise_bank


class FieldNoiseGenerator:
    """
    Sample noise patches from a pre-built noise bank and inject them
    into clean data.
    """

    def __init__(self, noise_bank: np.ndarray, seed: int = 42):
        """
        Parameters
        ----------
        noise_bank : np.ndarray, shape (N, nt, nx)
            Pre-extracted field noise patches.
        """
        self.noise_bank = noise_bank
        self.rng = np.random.default_rng(seed)

    def generate(self, shape: tuple[int, int]) -> np.ndarray:
        """Sample a noise patch from the bank and resize if needed."""
        idx = self.rng.integers(0, len(self.noise_bank))
        noise = self.noise_bank[idx].copy()

        if noise.shape != shape:
            noise = self._resize(noise, shape)
        return noise.astype(np.float32)

    def _resize(self, noise: np.ndarray, target_shape: tuple) -> np.ndarray:
        nt_s, nx_s = noise.shape
        nt_t, nx_t = target_shape

        if nt_s >= nt_t and nx_s >= nx_t:
            i0 = self.rng.integers(0, nt_s - nt_t + 1)
            j0 = self.rng.integers(0, nx_s - nx_t + 1)
            return noise[i0:i0+nt_t, j0:j0+nx_t]
        else:
            out = np.zeros(target_shape, dtype=noise.dtype)
            i0 = max(0, (nt_t - nt_s) // 2)
            j0 = max(0, (nx_t - nx_s) // 2)
            out[i0:i0+min(nt_s, nt_t), j0:j0+min(nx_s, nx_t)] = (
                noise[:min(nt_s, nt_t), :min(nx_s, nx_t)]
            )
            return out


# ===================================================================
# Convenience: create all noise generators
# ===================================================================

def create_noise_generators(
    noise_bank: Optional[np.ndarray] = None,
    seed: int = 42,
) -> dict[str, object]:
    """Return a dict of noise generators keyed by type."""
    generators = {
        "gaussian": GaussianNoiseGenerator(std=0.1, seed=seed),
        "mixed": MixedNoiseGenerator(seed=seed),
    }
    if noise_bank is not None:
        generators["field"] = FieldNoiseGenerator(noise_bank, seed=seed)
    return generators


# ===================================================================
# Noise statistics (for Gap Profiling)
# ===================================================================

def compute_noise_statistics(noise: np.ndarray, dt: float = 0.004) -> dict:
    """Compute summary statistics of a noise patch."""
    flat = noise.flatten()

    # Amplitude stats
    stats = {
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "skewness": float(np.mean((flat - np.mean(flat))**3) / (np.std(flat)**3 + 1e-10)),
        "kurtosis": float(np.mean((flat - np.mean(flat))**4) / (np.std(flat)**4 + 1e-10)),
    }

    # Spectral stats
    nt = noise.shape[0]
    spec = np.abs(fft(noise, axis=0)).mean(axis=1)
    freqs = fftfreq(nt, d=dt)[:nt//2]
    spec = spec[:nt//2]

    total_energy = np.sum(spec)
    if total_energy > 0:
        centroid = np.sum(freqs * spec) / total_energy
        # Spectral flatness
        geometric_mean = np.exp(np.mean(np.log(spec + 1e-10)))
        arithmetic_mean = np.mean(spec)
        flatness = geometric_mean / (arithmetic_mean + 1e-10)
    else:
        centroid = 0.0
        flatness = 1.0

    stats["spectral_centroid_hz"] = float(centroid)
    stats["spectral_flatness"] = float(flatness)

    return stats
