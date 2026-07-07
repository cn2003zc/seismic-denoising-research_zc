"""
Composable transforms for SeismicSample objects.

Each transform is a callable that takes a SeismicSample and returns a
(possibly modified) SeismicSample.  Transforms are designed to be chained
via ``Compose``.

All transforms operate in-place where efficient, but return the sample
for chainability.
"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fft2, fftshift, fftfreq
from scipy.ndimage import sobel, gaussian_filter, uniform_filter
from scipy.signal import hilbert

from .seismic_sample import SeismicSample, SeismicMeta


# ====================================================================
# Base
# ====================================================================

class Transform:
    """Base class for all transforms."""
    def __call__(self, sample: SeismicSample) -> SeismicSample:
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.__class__.__name__


class Compose(Transform):
    """Chain transforms sequentially."""
    def __init__(self, *transforms: Transform):
        self.transforms = transforms

    def __call__(self, sample: SeismicSample) -> SeismicSample:
        for t in self.transforms:
            sample = t(sample)
        return sample

    def __repr__(self) -> str:
        return " → ".join(str(t) for t in self.transforms)


# ====================================================================
# Noise injection transforms
# ====================================================================

class AddGaussianNoise(Transform):
    """Add Gaussian white noise.  The persistent ``self.rng`` is used on every
    call so that results are reproducible when a fixed seed is provided at
    construction time.  Multi-worker DataLoader support (if needed) should be
    handled via ``worker_init_fn``, not by re-seeding inside this transform.
    """
    def __init__(self, std: float = 0.1, seed: int | None = None):
        self.std = std
        self.rng = np.random.RandomState(seed)

    def __call__(self, sample: SeismicSample) -> SeismicSample:
        if sample.noise is not None:
            import warnings
            warnings.warn("Overwriting existing noise field in AddGaussianNoise")
        noise = self.rng.randn(*sample.amplitude.shape).astype(np.float32) * self.std
        sample.noise = noise
        sample.amplitude = sample.amplitude + noise
        return sample


class AddFieldExtractedNoise(Transform):
    """Add noise sampled from a pre-extracted field noise bank."""
    def __init__(self, noise_bank: np.ndarray, seed: int | None = None):
        """
        Parameters
        ----------
        noise_bank : np.ndarray, shape (n_patches, nt, nx)
            Pre-extracted noise patches from field data.
        """
        if noise_bank.ndim != 3:
            raise ValueError(f"noise_bank must be 3D (n_patches, nt, nx), got {noise_bank.ndim}D")
        self.noise_bank = noise_bank.astype(np.float32)
        self.rng = np.random.RandomState(seed)

    def __call__(self, sample: SeismicSample) -> SeismicSample:
        if sample.noise is not None:
            import warnings
            warnings.warn("Overwriting existing noise field in AddFieldExtractedNoise")
        rng = self.rng
        idx = rng.randint(0, len(self.noise_bank))
        noise = self.noise_bank[idx]
        # Resize to match sample if needed
        if noise.shape != sample.amplitude.shape:
            noise = _resize_patch(noise, sample.amplitude.shape, rng)
        sample.noise = noise
        sample.amplitude = sample.amplitude + noise
        return sample


class AddMixedNoise(Transform):
    """Add mixed noise: Gaussian + linear events + sparse spikes."""
    def __init__(
        self,
        gaussian_std: float = 0.05,
        n_linear_events: int = 2,
        linear_amplitude_range: tuple = (0.1, 0.3),
        spike_rate: float = 0.001,
        spike_amplitude: float = 0.5,
        seed: int | None = None,
    ):
        self.gaussian_std = gaussian_std
        self.n_linear_events = n_linear_events
        self.linear_amplitude_range = linear_amplitude_range
        self.spike_rate = spike_rate
        self.spike_amplitude = spike_amplitude
        self.rng = np.random.RandomState(seed)

    def __call__(self, sample: SeismicSample) -> SeismicSample:
        if sample.noise is not None:
            import warnings
            warnings.warn("Overwriting existing noise field in AddMixedNoise")
        nt, nx = sample.amplitude.shape
        noise = np.zeros((nt, nx), dtype=np.float32)
        rng = self.rng

        # Gaussian
        noise += rng.randn(nt, nx).astype(np.float32) * self.gaussian_std

        # Linear events (vectorized over traces)
        t_coords = np.arange(nt)[:, np.newaxis]   # (nt, 1)
        x_coords = np.arange(nx)[np.newaxis, :]    # (1, nx)

        for _ in range(self.n_linear_events):
            amp = rng.uniform(*self.linear_amplitude_range)
            slope = rng.uniform(-0.5, 0.5)  # ms/trace
            t0 = rng.randint(0, nt)
            phase = rng.uniform(0, 2 * np.pi)

            it_coords = t0 + slope * x_coords       # (1, nx)
            t_rel = t_coords - it_coords            # (nt, nx)
            sigma_t = 5
            envelope = np.exp(-0.5 * (t_rel / sigma_t) ** 2)
            wavelet = envelope * np.cos(2 * np.pi * 0.05 * t_rel + phase)
            noise += amp * wavelet

        # Sparse spikes
        spike_mask = rng.rand(nt, nx) < self.spike_rate
        noise[spike_mask] += self.spike_amplitude * rng.randn(spike_mask.sum())

        sample.noise = noise.astype(np.float32)
        sample.amplitude = sample.amplitude + sample.noise
        return sample


# ====================================================================
# Attribute computation transforms
# ====================================================================

class ComputeDip(Transform):
    """Compute local dip via structure tensor.

    Populates ``sample.attributes["dip"]`` with dip in ms/m.
    """
    def __init__(self, smooth_sigma: float = 3.0):
        self.smooth_sigma = smooth_sigma

    def __call__(self, sample: SeismicSample) -> SeismicSample:
        dip = _compute_dip_field(sample.amplitude, sample.meta.dt, sample.meta.dx, self.smooth_sigma)
        sample.attributes["dip"] = dip
        return sample


class ComputeFK(Transform):
    """Compute 2D FK magnitude spectrum.

    Populates ``sample.attributes["fk"]`` with log-magnitude FK spectrum.
    Populates ``sample.attributes["fk_freq"]`` and ``sample.attributes["fk_k"]``
    with corresponding axes.
    """
    def __call__(self, sample: SeismicSample) -> SeismicSample:
        f_axis, k_axis, fk_db = _compute_fk(sample.amplitude, sample.meta.dt, sample.meta.dx)
        sample.attributes["fk"] = fk_db
        sample.attributes["fk_freq"] = f_axis
        sample.attributes["fk_k"] = k_axis
        return sample


class ComputeCoherence(Transform):
    """Compute trace-to-trace local coherence (semblance-like).

    Populates ``sample.attributes["coherence"]``.
    """
    def __init__(self, window_size: int = 5):
        self.window_size = window_size

    def __call__(self, sample: SeismicSample) -> SeismicSample:
        coh = _compute_coherence(sample.amplitude, self.window_size)
        sample.attributes["coherence"] = coh
        return sample


class ComputeInstantaneousPhase(Transform):
    """Compute instantaneous phase via Hilbert transform.

    Populates ``sample.attributes["instantaneous_phase"]`` with radians in [-π, π].
    """
    def __call__(self, sample: SeismicSample) -> SeismicSample:
        phase = _compute_instantaneous_phase(sample.amplitude)
        sample.attributes["instantaneous_phase"] = phase
        return sample


class ComputeInstantaneousFrequency(Transform):
    """Compute instantaneous frequency [Hz] from the time derivative of phase."""
    def __init__(self, smooth_sigma: float = 3.0):
        self.smooth_sigma = smooth_sigma

    def __call__(self, sample: SeismicSample) -> SeismicSample:
        if "instantaneous_phase" not in sample.attributes:
            phase = _compute_instantaneous_phase(sample.amplitude)
            sample.attributes["instantaneous_phase"] = phase
        phase = sample.attributes["instantaneous_phase"]
        inst_freq = _compute_instantaneous_frequency(phase, sample.meta.dt, self.smooth_sigma)
        sample.attributes["instantaneous_frequency"] = inst_freq
        return sample


class ComputeAllAttributes(Transform):
    """Convenience: compute all standard wavefield attributes."""
    def __init__(self, dip_sigma: float = 3.0, coh_window: int = 5, freq_sigma: float = 3.0):
        self.dip = ComputeDip(dip_sigma)
        self.fk = ComputeFK()
        self.coh = ComputeCoherence(coh_window)
        self.phase = ComputeInstantaneousPhase()
        self.freq = ComputeInstantaneousFrequency(freq_sigma)

    def __call__(self, sample: SeismicSample) -> SeismicSample:
        sample = self.dip(sample)
        sample = self.fk(sample)
        sample = self.coh(sample)
        sample = self.phase(sample)
        sample = self.freq(sample)
        return sample


# ====================================================================
# Normalization transforms
# ====================================================================

class MinMaxNormalize(Transform):
    """Scale amplitude to [0, 1] using global min/max.

    .. note::
        This transform assumes noise is additive and zero-mean.
        ``clean`` is normalized using ``vmin`` from ``amplitude``,
        which is correct only when ``noise`` has zero mean.
        If your noise is not zero-mean, consider providing separate
        clean_vmin/clean_vmax or using TraceWiseStandardize instead.
    """
    def __init__(self, vmin: float | None = None, vmax: float | None = None):
        self.vmin = vmin
        self.vmax = vmax

    def __call__(self, sample: SeismicSample) -> SeismicSample:
        vmin = self.vmin if self.vmin is not None else sample.amplitude.min()
        vmax = self.vmax if self.vmax is not None else sample.amplitude.max()
        denom = vmax - vmin
        if denom < 1e-10:
            denom = 1.0
        sample.amplitude = (sample.amplitude - vmin) / denom
        if sample.noise is not None:
            sample.noise = sample.noise / denom
        if sample.clean is not None:
            sample.clean = (sample.clean - vmin) / denom
        return sample


class TraceWiseStandardize(Transform):
    """Per-trace z-score standardization (zero mean, unit variance)."""
    def __call__(self, sample: SeismicSample) -> SeismicSample:
        mean = np.mean(sample.amplitude, axis=0, keepdims=True)
        std = np.std(sample.amplitude, axis=0, keepdims=True)
        std[std < 1e-10] = 1.0

        sample.amplitude = (sample.amplitude - mean) / std

        if sample.noise is not None:
            sample.noise = sample.noise / std  # noise is zero-mean
        if sample.clean is not None:
            sample.clean = (sample.clean - mean) / std

        return sample


# ====================================================================
# Patching
# ====================================================================

class ExtractPatches(Transform):
    """Extract overlapping patches from a larger volume.

    Returns a list of SeismicSamples, one per patch.  Use in a loop;
    this transform breaks the single-sample assumption.
    """
    def __init__(self, patch_size: tuple[int, int] = (128, 128), stride: int = 64):
        self.patch_size = patch_size
        self.stride = stride

    def __call__(self, sample: SeismicSample) -> list[SeismicSample]:
        patches = []
        nt, nx = sample.amplitude.shape
        pt, px = self.patch_size
        for it in range(0, nt - pt + 1, self.stride):
            for ix in range(0, nx - px + 1, self.stride):
                p = SeismicSample(
                    amplitude=sample.amplitude[it:it+pt, ix:ix+px].copy(),
                    meta=copy.deepcopy(sample.meta),
                    noise=(
                        sample.noise[it:it+pt, ix:ix+px].copy()
                        if sample.noise is not None
                        else None
                    ),
                    clean=(
                        sample.clean[it:it+pt, ix:ix+px].copy()
                        if sample.clean is not None
                        else None
                    ),
                )
                p.meta.nt, p.meta.nx = pt, px
                patches.append(p)
        return patches


# ====================================================================
# Internal helpers
# ====================================================================

def _resize_patch(noise: np.ndarray, target_shape: tuple, rng: np.random.RandomState) -> np.ndarray:
    """Random crop or pad noise patch to target_shape."""
    nt_t, nx_t = target_shape
    nt_s, nx_s = noise.shape
    if nt_s >= nt_t and nx_s >= nx_t:
        i0 = rng.randint(0, nt_s - nt_t + 1)
        j0 = rng.randint(0, nx_s - nx_t + 1)
        return noise[i0:i0+nt_t, j0:j0+nx_t]
    else:
        out = np.zeros(target_shape, dtype=noise.dtype)
        i0 = max(0, (nt_t - nt_s) // 2)
        j0 = max(0, (nx_t - nx_s) // 2)
        out[i0:i0+min(nt_s, nt_t), j0:j0+min(nx_s, nx_t)] = noise[
            :min(nt_s, nt_t), :min(nx_s, nx_t)
        ]
        return out


def _compute_dip_field(data: np.ndarray, dt: float, dx: float, sigma: float) -> np.ndarray:
    """Structure tensor dip estimation.  Returns dip in ms/m."""
    gx = sobel(data, axis=1) / dx
    gt = sobel(data, axis=0) / dt

    Gxx = gaussian_filter(gx * gx, sigma)
    Gtt = gaussian_filter(gt * gt, sigma)
    Gxt = gaussian_filter(gx * gt, sigma)

    dip_rad = 0.5 * np.arctan2(2 * Gxt, Gxx - Gtt + 1e-10)
    return np.tan(dip_rad) * (dt * 1000) / dx  # ms/m


def _compute_fk(data: np.ndarray, dt: float, dx: float):
    """Compute 2D FK spectrum."""
    fk_2d = fft2(data)
    fk_shifted = fftshift(fk_2d)
    fk_mag = np.abs(fk_shifted)

    nt, nx = data.shape
    f_axis = fftshift(fftfreq(nt, d=dt))
    k_axis = fftshift(fftfreq(nx, d=dx / 1000.0))  # cycles/km if dx in m

    return f_axis, k_axis, 20 * np.log10(fk_mag + 1e-10)


def _compute_coherence(data: np.ndarray, window_size: int) -> np.ndarray:
    """Trace-to-trace local cross-correlation (vectorized)."""
    from numpy.lib.stride_tricks import sliding_window_view

    nt, nx = data.shape
    hw = window_size // 2
    if hw < 1:
        hw = 1

    # Extract sliding windows for all adjacent trace pairs at once
    # windows1[i, j, k] where i=time idx, j=trace idx, k=within-window sample
    windows1 = sliding_window_view(data[hw:-hw, :-1], window_size, axis=0)  # (nt-2hw, nx-1, window)
    windows2 = sliding_window_view(data[hw:-hw, 1:], window_size, axis=0)   # (nt-2hw, nx-1, window)

    mean1 = windows1.mean(axis=-1, keepdims=True)
    mean2 = windows2.mean(axis=-1, keepdims=True)

    centered1 = windows1 - mean1
    centered2 = windows2 - mean2

    numerator = (centered1 * centered2).sum(axis=-1)
    denominator = np.sqrt((centered1**2).sum(axis=-1) * (centered2**2).sum(axis=-1))

    coh = numerator / (denominator + 1e-10)
    coh = np.nan_to_num(coh, nan=0.0)

    return coh.astype(np.float32)


def _compute_instantaneous_phase(data: np.ndarray) -> np.ndarray:
    """Instantaneous phase via Hilbert transform along time axis."""
    analytic = hilbert(data, axis=0)
    return np.angle(analytic)


def _compute_instantaneous_frequency(phase: np.ndarray, dt: float, sigma: float) -> np.ndarray:
    """Instantaneous frequency [Hz] from phase time derivative."""
    # Unwrap phase along time axis
    phase_unwrapped = np.unwrap(phase, axis=0)
    # Central difference
    freq = np.zeros_like(phase_unwrapped)
    freq[1:-1, :] = (phase_unwrapped[2:, :] - phase_unwrapped[:-2, :]) / (2 * 2 * np.pi * dt)
    freq[0, :] = (phase_unwrapped[1, :] - phase_unwrapped[0, :]) / (2 * np.pi * dt)
    freq[-1, :] = (phase_unwrapped[-1, :] - phase_unwrapped[-2, :]) / (2 * np.pi * dt)
    # Smooth
    return gaussian_filter(freq, sigma=sigma)


import copy  # noqa: E402 (used in ExtractPatches)
