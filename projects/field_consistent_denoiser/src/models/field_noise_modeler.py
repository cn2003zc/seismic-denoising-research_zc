"""
Field-consistent Ground-Roll Noise Modeler (Innovation ①).

Parameterizes ground-roll from field data statistics:
  - Dispersion curve: dominant frequency, group velocity range
  - FK energy cone: width, center velocity, energy fraction
  - Mixing ratios: ground-roll vs random vs spike proportions

Then generates realistic training patches matching these statistics.
The generated noise preserves the FK structure of real ground-roll,
unlike Gaussian or simple linear-event generators.
"""

import numpy as np
from numpy.fft import fft2, fftshift, fftfreq
from scipy.ndimage import gaussian_filter
from typing import Optional


# ===================================================================
# Statistical profiler: extract ground-roll params from field data
# ===================================================================

class GroundRollProfiler:
    """
    Profile ground-roll statistics from field seismic data or noise bank.

    Extracts:
      - Dominant frequency (f0)
      - Apparent velocity range (v_min, v_max)
      - FK energy concentration in the ground-roll cone
      - Energy fraction (what % of total is ground-roll)
    """

    def __init__(self, dt: float = 0.004, dx: float = 25.0):
        self.dt = dt
        self.dx = dx

    def profile(self, noise_patches: np.ndarray) -> dict:
        """
        Parameters
        ----------
        noise_patches : (N, nt, nx) array of field noise samples

        Returns
        -------
        stats : dict with ground-roll statistics
        """
        N, nt, nx = noise_patches.shape

        all_fk = []
        for i in range(min(N, 100)):
            fk = np.abs(fftshift(fft2(noise_patches[i])))
            all_fk.append(20 * np.log10(fk + 1e-10))
        avg_fk = np.mean(all_fk, axis=0)  # (nt, nx)

        f_axis = fftshift(fftfreq(nt, d=self.dt))
        k_axis = fftshift(fftfreq(nx, d=self.dx))

        # ---- FK energy distribution ---------------------------------------
        total_energy = np.sum(10 ** (avg_fk / 10))

        # Ground-roll region: f in [f_low, f_high], |k| > k_min
        f_low, f_high = 2.0, 25.0   # Hz — ground-roll dominant band
        k_min = 0.005                # 1/m — avoid vertical k=0 (reflections)

        f_grid, k_grid = np.meshgrid(f_axis, k_axis, indexing="ij")
        gr_region = (np.abs(f_grid) >= f_low) & (np.abs(f_grid) <= f_high) \
                  & (np.abs(k_grid) >= k_min)

        gr_energy = np.sum(10 ** (avg_fk[gr_region] / 10))
        gr_fraction = gr_energy / (total_energy + 1e-10)

        # ---- Dominant frequency in ground-roll band -----------------------
        if gr_region.any():
            f_in_gr = np.abs(f_grid[gr_region])
            weights = 10 ** (avg_fk[gr_region] / 10)
            f_dominant = float(np.average(f_in_gr, weights=weights))
        else:
            f_dominant = 12.0

        # ---- Apparent velocity range --------------------------------------
        # v = f / k for each point in ground-roll region
        with np.errstate(divide="ignore", invalid="ignore"):
            velocities = np.abs(f_grid[gr_region]) / (np.abs(k_grid[gr_region]) + 1e-10)
            velocities = velocities[np.isfinite(velocities)]
            velocities = velocities[velocities > 0]
            if len(velocities) > 0:
                v_lo = float(np.percentile(velocities, 10))
                v_hi = float(np.percentile(velocities, 90))
            else:
                v_lo, v_hi = 300.0, 1200.0

        # ---- Spectral slope (1/f^alpha) ----------------------------------
        spec_1d = np.mean(10 ** (avg_fk / 10), axis=1)
        f_pos = f_axis[f_axis > 0]
        spec_pos = spec_1d[f_axis > 0]
        if len(spec_pos) > 5:
            log_f = np.log(f_pos[1:])
            log_spec = np.log(spec_pos[1:] + 1e-10)
            slope, _ = np.polyfit(log_f, log_spec, 1)
            alpha = float(-slope)
        else:
            alpha = 2.0

        return {
            "f_dominant": f_dominant,
            "f_band": (f_low, f_high),
            "v_range": (v_lo, v_hi),
            "gr_energy_fraction": float(gr_fraction),
            "spectral_slope_alpha": alpha,
            "dt": self.dt,
            "dx": self.dx,
        }


# ===================================================================
# Ground-roll noise generator
# ===================================================================

class GroundRollGenerator:
    """
    Generate ground-roll noise patches matching field statistics.

    Uses a parameterized dispersive wave model:
      - Each frequency component propagates at its own phase velocity
      - Energy is concentrated in the FK cone defined by (f0, v_range)
      - Random phase per frequency gives realistic variability
    """

    def __init__(
        self,
        stats: dict,
        noise_std: float = 0.1,
        mixing_weights: dict | None = None,
        seed: int = 42,
    ):
        """
        Parameters
        ----------
        stats : dict
            Output of GroundRollProfiler.profile().
        noise_std : float
            Target std of output noise.
        mixing_weights : dict, optional
            Weights for noise-type mixing: {"ground_roll": 0.5, "random": 0.3, "spike": 0.2}.
        """
        self.stats = stats
        self.noise_std = noise_std
        self.mixing = mixing_weights or {"ground_roll": 0.5, "random": 0.35, "spike": 0.15}
        self.rng = np.random.default_rng(seed)

        # Derived parameters
        self.f0 = stats["f_dominant"]
        self.v_lo, self.v_hi = stats["v_range"]
        self.f_low, self.f_high = stats["f_band"]
        self.dt = stats.get("dt", 0.004)
        self.dx = stats.get("dx", 25.0)
        self.alpha = stats.get("spectral_slope_alpha", 2.0)

    def generate(self, shape: tuple[int, int]) -> np.ndarray:
        """
        Generate one ground-roll-dominant noise patch.

        Parameters
        ----------
        shape : (nt, nx) time × traces

        Returns
        -------
        noise : np.ndarray, shape (nt, nx), float32
        """
        nt, nx = shape
        noise = np.zeros((nt, nx), dtype=np.float64)

        # ---- (a) Dispersive ground-roll -----------------------------------
        gr_weight = self.mixing.get("ground_roll", 0.5)
        gr = self._generate_dispersive_ground_roll(nt, nx)
        noise += gr_weight * gr

        # ---- (b) Colored random noise (1/f^alpha) ------------------------
        rand_weight = self.mixing.get("random", 0.35)
        rand = self._generate_colored_noise(nt, nx)
        noise += rand_weight * rand

        # ---- (c) Sparse spike noise ---------------------------------------
        spike_weight = self.mixing.get("spike", 0.15)
        spike = self._generate_spike_noise(nt, nx)
        noise += spike_weight * spike

        # Normalize to target std
        noise = noise / (np.std(noise) + 1e-10) * self.noise_std
        return noise.astype(np.float32)

    def _generate_dispersive_ground_roll(self, nt: int, nx: int) -> np.ndarray:
        """Dispersive linear events in FK domain."""
        gr = np.zeros((nt, nx), dtype=np.float64)

        # Number of dispersive modes
        n_modes = self.rng.integers(2, 5)

        for _ in range(n_modes):
            # Random parameters within profiled ranges
            f_mode = self.rng.uniform(self.f_low, self.f_high)
            v_mode = self.rng.uniform(self.v_lo, self.v_hi)
            amplitude = self.rng.uniform(0.3, 1.0)

            # Build dispersive event: for each trace, create a wavelet
            # shifted by the travel time at that trace offset
            t_center = self.rng.integers(0, nt)

            for ix in range(nx):
                # Travel time offset for this trace
                offset_m = ix * self.dx
                dt_offset = offset_m / v_mode  # seconds
                # Convert to samples
                ds = int(dt_offset / self.dt)

                it = t_center + ds
                if it < 0 or it >= nt:
                    continue

                # Ricker-like wavelet centered at it
                sigma_t = int(0.5 / (f_mode * self.dt))  # samples
                sigma_t = max(sigma_t, 2)

                t_rel = np.arange(nt) - it
                envelope = np.exp(-0.5 * (t_rel / sigma_t) ** 2)
                phase = self.rng.uniform(0, 2 * np.pi)
                wavelet = envelope * np.cos(2 * np.pi * f_mode * np.arange(nt) * self.dt + phase)
                gr[:, ix] += amplitude * wavelet

        return gr

    def _generate_colored_noise(self, nt: int, nx: int) -> np.ndarray:
        """Colored noise with 1/f^alpha spectrum."""
        # White noise
        white = self.rng.normal(0, 1, (nt, nx))

        # Frequency filter: 1/f^(alpha/2) in Fourier domain
        f_axis = fftfreq(nt, d=self.dt)
        f_mag = np.abs(f_axis).reshape(-1, 1)

        # Avoid division by zero at DC
        f_mag[0, :] = f_mag[1, :] if nt > 1 else 1.0

        # Spectral shaping filter
        H = 1.0 / (f_mag ** (self.alpha / 2) + 1e-10)
        H = H / H.max()

        # Apply filter in frequency domain
        f_colored = np.zeros((nt, nx), dtype=np.complex128)
        for ix in range(nx):
            spec = np.fft.fft(white[:, ix])
            f_colored[:, ix] = spec * H.flatten()

        colored = np.fft.ifft(f_colored, axis=0).real
        return colored

    def _generate_spike_noise(self, nt: int, nx: int) -> np.ndarray:
        """Sparse spike noise (electrical, cultural)."""
        rate = self.rng.uniform(0.0005, 0.003)
        mask = self.rng.random((nt, nx)) < rate
        n_spikes = mask.sum()
        spikes = np.zeros((nt, nx), dtype=np.float64)
        if n_spikes > 0:
            spikes[mask] = self.rng.normal(0, 3.0, n_spikes)
        return spikes

    def generate_batch(self, shape: tuple[int, int], n: int) -> np.ndarray:
        """Generate n noise patches."""
        return np.stack([self.generate(shape) for _ in range(n)], axis=0)


# ===================================================================
# Convenience: create generator from noise bank
# ===================================================================

def create_gr_generator_from_bank(
    noise_bank: np.ndarray,
    dt: float = 0.004,
    dx: float = 25.0,
    seed: int = 42,
) -> GroundRollGenerator:
    """Profile field noise bank and create a matching generator."""
    profiler = GroundRollProfiler(dt=dt, dx=dx)
    stats = profiler.profile(noise_bank)
    print(f"  Ground-roll stats: f0={stats['f_dominant']:.0f}Hz, "
          f"v=[{stats['v_range'][0]:.0f},{stats['v_range'][1]:.0f}]m/s, "
          f"energy={stats['gr_energy_fraction']:.1%}")
    return GroundRollGenerator(stats, seed=seed)
