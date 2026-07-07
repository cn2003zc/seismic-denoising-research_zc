"""
Marmousi-style synthetic data generator.

Creates structurally complex clean seismic sections that serve as ground
truth.  No external data download required.

The generated model includes horizontal layers, folds, faults, and
channels — providing realistic geological complexity for denoising
benchmarks.
"""

import argparse
import os

import numpy as np
from numpy.fft import fft, ifft, fftfreq
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import interp1d


# =====================================================================
# Model geometry
# =====================================================================

def build_velocity_model(
    nt: int = 1024,
    nx: int = 512,
    dt: float = 0.004,
    dx: float = 25.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Build a structurally complex 2D interval velocity model [m/s].

    Includes:
      - Compaction-driven background velocity gradient
      - Folded sedimentary layers (sinusoidal + random perturbation)
      - Normal fault displacement
      - Channel cut-and-fill features
      - Unconformity truncation

    Returns velocity in m/s, shape (nt, nx) where nt is time samples
    converted from depth using a simple v(z) relationship.
    """
    rng = np.random.default_rng(seed)

    # ---- depth axis (estimated from average velocity) ----------------------
    v_avg = 2800.0  # m/s average
    z_max = v_avg * nt * dt / 2  # two-way travel time → depth
    z = np.linspace(0, z_max, nt)
    x = np.linspace(0, nx * dx, nx)

    # ---- background: compaction gradient ------------------------------
    v_background = 1800 + 0.6 * z  # m/s, increases with depth

    # ---- layer geometry: N layers with sinusoidal folding -----------
    n_layers = 15
    layer_boundaries_m = np.linspace(200, z_max - 200, n_layers)

    # Deform layers
    Z, X = np.meshgrid(z, x, indexing="ij")
    deformation = np.zeros((nt, nx), dtype=np.float64)

    for k in range(5):  # multiple fold wavelengths
        wavelength = rng.uniform(800, 3000)  # m
        amplitude = rng.uniform(30, 120)     # m
        phase = rng.uniform(0, 2 * np.pi)
        direction = rng.uniform(-0.3, 0.3)   # slight dip
        deformation += amplitude * np.sin(
            2 * np.pi * (X + direction * Z) / wavelength + phase
        )

    # ---- fault displacement -------------------------------------------
    n_faults = rng.integers(2, 5)
    fault_mask = np.zeros((nt, nx), dtype=np.float64)

    for _ in range(n_faults):
        fx = rng.integers(nx // 8, 7 * nx // 8)
        fz_start = rng.integers(0, nt // 3)
        throw = rng.uniform(-80, 80)  # m displacement

        for iz in range(fz_start, nt):
            displacement = throw * (1 - np.exp(-(iz - fz_start) / 200))
            fault_mask[iz, fx:] += displacement

    # ---- channel features -----------------------------------------
    channel_mask = np.zeros((nt, nx), dtype=np.float64)
    n_channels = rng.integers(2, 4)
    for _ in range(n_channels):
        cx = rng.integers(nx // 4, 3 * nx // 4)
        cz = rng.integers(nt // 4, 3 * nt // 4)
        ch_width = rng.integers(40, 120)  # m → px
        ch_width_px = int(ch_width / dx)
        ch_depth = rng.uniform(15, 50)    # m

        for ix in range(max(0, cx - ch_width_px), min(nx, cx + ch_width_px)):
            dist = abs(ix - cx) / ch_width_px
            sag = ch_depth * np.exp(-2 * dist**2)
            channel_mask[:, ix] += sag * np.exp(
                -0.5 * ((Z[:, ix] - cz * v_avg * dt / 2) / (ch_depth * 2)) ** 2
            )

    # ---- combine -------------------------------------------------------
    total_deformation = deformation + fault_mask + channel_mask

    # Build velocity model: background + perturbed layer boundaries
    velocity = v_background[:, np.newaxis] + np.zeros((1, nx))

    # Add layer-based velocity contrasts along continuous 1D interfaces
    # Use the time-axis mean of the deformation field to produce a smooth
    # 1D curve for each layer boundary.
    deformation_1d = total_deformation.mean(axis=0)  # (nx,) — one value per trace
    for lb in layer_boundaries_m:
        lb_deformed = lb + deformation_1d  # (nx,) — scalar per trace
        t_idx = np.clip((2 * lb_deformed / v_avg / dt).astype(int), 0, nt - 1)
        for ix in range(nx):
            ti = t_idx[ix]
            velocity[max(0, ti-3):min(nt, ti+3), ix] += rng.uniform(50, 200)

    # Smooth slightly for numerical stability
    velocity = gaussian_filter(velocity, sigma=(2, 2))

    # Ensure physical bounds
    velocity = np.clip(velocity, 1500, 5500)

    return velocity.astype(np.float32)


# =====================================================================
# Seismic modelling (convolutional)
# =====================================================================

def velocity_to_reflectivity(velocity: np.ndarray) -> np.ndarray:
    """Convert interval velocity to normal-incidence reflectivity."""
    # Acoustic impedance ≈ velocity (constant density assumption)
    reflectivity = np.zeros_like(velocity)
    reflectivity[1:, :] = (
        (velocity[1:, :] - velocity[:-1, :])
        / (velocity[1:, :] + velocity[:-1, :] + 1e-10)
    )
    # Attenuate deep reflectivity for realism (spherical divergence)
    nt = velocity.shape[0]
    t_gain = np.linspace(1, 3, nt)[:, np.newaxis]
    reflectivity = reflectivity / t_gain
    return reflectivity.astype(np.float32)


def convolve_ricker(
    reflectivity: np.ndarray,
    dt: float = 0.004,
    f_peak: float = 30.0,
) -> np.ndarray:
    """Convolve reflectivity with Ricker wavelet."""
    # Ricker wavelet
    t_wave = np.arange(-0.1, 0.1, dt)
    t2 = (np.pi * f_peak * t_wave) ** 2
    wavelet = (1 - 2 * t2) * np.exp(-t2)
    wavelet = wavelet / np.max(np.abs(wavelet))

    nt, nx = reflectivity.shape
    nw = len(wavelet)
    seismic = np.zeros((nt + nw - 1, nx), dtype=np.float64)

    for ix in range(nx):
        seismic[:, ix] = np.convolve(reflectivity[:, ix], wavelet, mode="full")

    # Trim to original length
    seismic = seismic[:nt, :]
    return seismic.astype(np.float32)


# =====================================================================
# Main generation
# =====================================================================

def generate(
    nt: int = 1024,
    nx: int = 512,
    dt: float = 0.004,
    dx: float = 25.0,
    f_peak: float = 30.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a clean Marmousi-style seismic section.

    Returns
    -------
    seismic : np.ndarray, shape (nt, nx)
        Clean post-stack seismic amplitudes.
    velocity : np.ndarray, shape (nt, nx)
        Interval velocity model (for reference).
    """
    print(f"Generating Marmousi-style model: {nt}×{nx}, dt={dt}s, dx={dx}m")
    velocity = build_velocity_model(nt=nt, nx=nx, dt=dt, dx=dx, seed=seed)
    reflectivity = velocity_to_reflectivity(velocity)
    seismic = convolve_ricker(reflectivity, dt=dt, f_peak=f_peak)

    # Normalize
    seismic = seismic / (np.std(seismic) + 1e-10)
    seismic = seismic.astype(np.float32)

    print(f"  velocity range: [{velocity.min():.0f}, {velocity.max():.0f}] m/s")
    print(f"  seismic std:    {np.std(seismic):.4f}")
    print(f"  seismic range:  [{seismic.min():.3f}, {seismic.max():.3f}]")

    return seismic, velocity


# =====================================================================
# CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Generate Marmousi-style synthetic seismic data")
    parser.add_argument("--nt", type=int, default=1024, help="Time samples")
    parser.add_argument("--nx", type=int, default=512, help="Number of traces")
    parser.add_argument("--dt", type=float, default=0.004, help="Sampling interval [s]")
    parser.add_argument("--dx", type=float, default=25.0, help="Trace interval [m]")
    parser.add_argument("--f-peak", type=float, default=30.0, help="Ricker peak frequency [Hz]")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="data/marmousi",
                        help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    seismic, velocity = generate(
        nt=args.nt, nx=args.nx, dt=args.dt, dx=args.dx,
        f_peak=args.f_peak, seed=args.seed,
    )

    np.save(os.path.join(args.output_dir, "clean_seismic.npy"), seismic)
    np.save(os.path.join(args.output_dir, "velocity_model.npy"), velocity)

    # Save metadata
    import json
    meta = {
        "nt": args.nt, "nx": args.nx,
        "dt": args.dt, "dx": args.dx,
        "f_peak": args.f_peak,
        "seed": args.seed,
        "seismic_std": float(np.std(seismic)),
        "seismic_min": float(seismic.min()),
        "seismic_max": float(seismic.max()),
    }
    with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved to {args.output_dir}/")
    print(f"  clean_seismic.npy  ({seismic.shape}, {seismic.dtype})")
    print(f"  velocity_model.npy ({velocity.shape}, {velocity.dtype})")
    print(f"  metadata.json")


if __name__ == "__main__":
    main()
