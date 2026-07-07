# Step A0: Domain Gap Profiling — Design Document

**Date:** 2026-06-30
**Status:** Design Complete — Ready for Implementation
**Goal:** Empirically quantify the distributional differences between synthetic and field seismic data across six dimensions, providing data-driven evidence for H1 (Noise Gap) and H2 (Field-consistent Representation Gap).

---

## 0. Why This Step Matters

For a TGRS/Geophysics paper, the logic must be:

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Prove the   │ ──→ │  Propose a  │ ──→ │  Show the   │
│  problem     │     │  solution   │     │  solution   │
│  exists      │     │  (method)   │     │  works      │
└─────────────┘     └─────────────┘     └─────────────┘
```

Most papers skip the first step. A0 fills it with **quantitative, visualizable evidence**.

If A0 reveals **no systematic differences** between synthetic and field data, the entire hypothesis collapses — and we discover this early, before investing months in method development.

---

## 1. Profiling Dimensions

Six dimensions, each mapping to a specific hypothesis or design decision:

| Dimension | Maps To | What We Measure | Expected Finding |
|-----------|---------|-----------------|-----------------|
| **D1: Amplitude Statistics** | $G_R$ (amplitude sub-component) | mean, std, skewness, kurtosis, histogram | Field has narrower std (cf. Quesada 2025: 0.124 vs 1.052) |
| **D2: Noise Spectrum** | $G_N$ (noise gap) | Average amplitude spectrum (dB vs Hz) in noise-only windows | Field noise is colored (not white), with energy concentrated in low frequencies |
| **D3: FK Energy Distribution** | $G_N$ + $G_R$ | 2D FK spectrum; energy distribution across wavenumbers | Field has ground-roll energy cone + acquisition footprint absent in synthetic |
| **D4: Dip Distribution** | $G_R$ (structural sub-component) | Local dip histogram from structure tensor | Field has broader dip distribution; synthetic is simpler |
| **D5: Coherence Distribution** | $G_R$ (structural sub-component) | Local coherence histogram | Field has lower overall coherence due to noise + geological complexity |
| **D6: Instantaneous Phase** | $G_R$ (phase sub-component) | Phase distribution uniformity | Field phase is more perturbed by noise; synthetic phase is cleaner |

---

## 2. Data Preparation

### Input Data

```
Synthetic Source:    Marmousi post-stack (clean)
                     + 3 noise variants:
                       N1: Gaussian (σ matched to field noise level)
                       N2: Mixed synthetic (Gaussian + linear events + spikes)
                       N3: Field-extracted residual noise

Field Source:        F3 Block (Netherlands North Sea)
                     - Extract 100+ representative patches (64×64 or 128×128)
                     - Select patches from:
                       (a) Structurally complex zones (faults, channels)
                       (b) Flat-lying zones (simple stratigraphy)
                       (c) Near-salt zones (if available)
```

### Noise Window Extraction for Field Data

For D2 (noise spectrum), need "noise-only" regions from field data:
- **Option 1:** Pre-first-arrival windows (if pre-stack gathers available)
- **Option 2:** Deep sections below identifiable reflectors
- **Option 3:** Estimate via signal/noise separation using structure-oriented filtering (compute difference)

> **Recommendation:** Use Option 3 for F3 post-stack data — apply a structure-oriented filter (e.g., `dip-steered median filter` from `scipy.ndimage`) and treat the residual as an estimate of the noise component.

---

## 3. Computation Methods

### D1: Amplitude Statistics

```python
# Per patch
def compute_amplitude_stats(patch_2d):
    flat = patch_2d.flatten()
    return {
        'mean': np.mean(flat),
        'std': np.std(flat),
        'skewness': scipy.stats.skew(flat),
        'kurtosis': scipy.stats.kurtosis(flat),
        'percentiles': np.percentile(flat, [1, 5, 25, 50, 75, 95, 99])
    }

# Aggregate across patches
# Output: side-by-side histograms (synthetic vs field)
#         table of summary statistics
```

**Key metric for gap quantification:**
- Wasserstein distance between synthetic and field amplitude distributions
- Normalize by field std to get a dimensionless gap metric

### D2: Noise Spectrum

```python
def compute_noise_spectrum(noise_patch_2d, dt=0.004):
    # Average across spatial dimension (traces)
    n_traces = noise_patch_2d.shape[1]
    spectra = []
    for i in range(n_traces):
        trace = noise_patch_2d[:, i]
        f, Pxx = scipy.signal.welch(trace, fs=1/dt, nperseg=256)
        spectra.append(Pxx)
    avg_spectrum = np.mean(spectra, axis=0)
    return f, 10 * np.log10(avg_spectrum)
```

**Key metric for gap quantification:**
- Spectral centroid difference
- Spectral bandwidth ratio (field / synthetic)
- Correlation coefficient between field and synthetic noise spectra

### D3: FK Energy Distribution

```python
def compute_fk_spectrum(patch_2d, dt=0.004, dx=25.0):
    # 2D FFT
    fk_2d = np.fft.fft2(patch_2d)
    fk_shifted = np.fft.fftshift(fk_2d)
    fk_magnitude = np.abs(fk_shifted)

    # Frequency and wavenumber axes
    nt, nx = patch_2d.shape
    f_axis = np.fft.fftshift(np.fft.fftfreq(nt, d=dt))
    k_axis = np.fft.fftshift(np.fft.fftfreq(nx, d=dx))

    return f_axis, k_axis, 20 * np.log10(fk_magnitude + 1e-10)
```

**Key gap metrics:**
- Energy distribution across FK quadrants (signal cone vs noise quadrants)
- Ground-roll energy concentration (low-f, high-k region)
- Wavenumber bandwidth at dominant frequency

### D4: Dip Distribution

```python
def compute_dip_field(patch_2d, dt=0.004, dx=25.0):
    # Structure tensor approach
    from scipy.ndimage import sobel

    # Gradient components (in samples, then convert to physical units)
    gx = sobel(patch_2d, axis=1) / dx     # horizontal gradient [amplitude/m]
    gt = sobel(patch_2d, axis=0) / dt     # vertical gradient [amplitude/s]

    # Structure tensor (smoothed)
    from scipy.ndimage import gaussian_filter
    Gxx = gaussian_filter(gx * gx, sigma=3)
    Gtt = gaussian_filter(gt * gt, sigma=3)
    Gxt = gaussian_filter(gx * gt, sigma=3)

    # Local dip angle: θ = 0.5 * arctan2(2*Gxt, Gxx - Gtt)
    dip_rad = 0.5 * np.arctan2(2 * Gxt, Gxx - Gtt)

    # Convert to apparent dip [ms/m] or [s/km]
    # dip_time = tan(θ) * (dt/dx) converted to ms/m
    dip_ms_per_m = np.tan(dip_rad) * (dt * 1000) / dx

    return dip_ms_per_m

def compute_dip_histogram(dip_field):
    return np.histogram(dip_field.flatten(), bins=50, range=(-5, 5))
```

**Key gap metrics:**
- Dip distribution entropy (higher = more structural complexity)
- Percentage of near-zero dip (flat layers)
- Dip range (max - min) at 5th-95th percentile
- KL divergence between synthetic and field dip distributions

### D5: Coherence Distribution

```python
def compute_coherence(patch_2d, window_size=5):
    # Trace-to-trace cross-correlation (sliding window)
    nt, nx = patch_2d.shape
    coherence_map = np.zeros((nt - 2*window_size, nx - 1))

    half_w = window_size // 2
    for i in range(nx - 1):
        for j in range(window_size, nt - window_size):
            trace1 = patch_2d[j-half_w:j+half_w+1, i]
            trace2 = patch_2d[j-half_w:j+half_w+1, i+1]
            corr = np.corrcoef(trace1, trace2)[0, 1]
            coherence_map[j-window_size, i] = corr if not np.isnan(corr) else 0

    return coherence_map
```

**Key gap metric:**
- Mean coherence (field should be lower due to noise)
- Coherence distribution spread (field should be broader)
- Coherence-dip joint distribution (2D histogram)

### D6: Instantaneous Phase Distribution

```python
def compute_instantaneous_phase(patch_2d):
    # Hilbert transform along time axis
    analytic = scipy.signal.hilbert(patch_2d, axis=0)
    instantaneous_phase = np.angle(analytic)  # [-π, π]

    return instantaneous_phase

def compute_phase_uniformity(phase_field):
    # Test uniformity: Kolmogorov-Smirnov test against uniform distribution
    flat_phase = phase_field.flatten()
    # Rayleigh test for circular uniformity
    from scipy.stats import kstest
    # Normalize to [0, 1]
    normalized = (flat_phase + np.pi) / (2 * np.pi)
    ks_stat, p_value = kstest(normalized, 'uniform')
    return ks_stat, p_value
```

**Key gap metric:**
- KS statistic against uniform distribution (higher = less uniform = noisier phase)
- For clean synthetic: phase should be close to uniform for random reflectivity
- For field: phase distribution may deviate due to correlated noise structure

---

## 4. Output: The Gap Profiling Report

### 4.1 Summary Table

```
Dimension           Synthetic (Marmousi)    Field (F3 Block)     Gap Metric         p-value       Supports
─────────────────────────────────────────────────────────────────────────────────────────────────────────
Amplitude std       1.05                    0.12 ± 0.03          W₂ = 0.93          < 0.001       H2
Spectral centroid   45 Hz                   18 Hz                Δf = 27 Hz         < 0.001       H1
FK: ground-roll %   ~0%                     25-40%               ΔE = 35%           —             H1
Dip entropy         2.1 bits                3.8 bits             ΔH = 1.7 bits      < 0.001       H2
Mean coherence      0.85                    0.52 ± 0.08          ΔC = 0.33          < 0.001       H2
Phase uniformity    0.12 (KS)               0.38 (KS)            ΔKS = 0.26         < 0.001       H1+H2
```

### 4.2 Figure Plan

| Figure | Content | Placement |
|--------|---------|-----------|
| **Fig 1** | Side-by-side: synthetic patch, field patch, noise residual for each | Introduction |
| **Fig 2** | D1-D3 composite: amplitude histograms, noise spectra, FK spectra (synthetic vs field) | Section 2 (Problem Analysis) |
| **Fig 3** | D4-D6 composite: dip histograms, coherence maps, phase distributions | Section 2 |
| **Fig 4** | Joint distribution: coherence-dip 2D histogram (synthetic vs field) | Section 2 |
| **Fig 5** | Gap summary: radar chart or bar chart showing 6 gap dimensions | Section 2 (Summary) |

### 4.3 Key Narrative

> "Figure X reveals systematic differences across all six wavefield dimensions. The synthetic data (trained with Gaussian noise) exhibits an amplitude distribution centered at μ=0 with σ=1.05, whereas the field data (F3 Block) shows σ=0.12 with substantial negative skew. In the FK domain, field data contains a concentrated ground-roll energy cone (25-40% of total energy in the f<20Hz, k>0.01 m⁻¹ quadrant) that is entirely absent from Gaussian-noise synthetic data. Dip distributions are 1.8× more entropic in field data, reflecting geological complexity not captured in simplified synthetic models. These six dimensions together define the controllable domain gap that our method addresses."

---

## 5. Interpretation Guide

### Scenario A: All 6 dimensions show significant gap (p < 0.01)

→ **Strong support for both H1 and H2.** Proceed with method development. The profiling figures become Section 2 of the paper.

### Scenario B: D2-D3 (noise-related) significant, D4-D6 (structure-related) not significant

→ **Support for H1 only.** The domain gap is mostly noise. Reframe paper around $G_N$ as the dominant factor. Drop or simplify the multi-attribute input component.

### Scenario C: D4-D6 significant, D2-D3 not significant

→ **Support for H2 only.** The domain gap is mostly representation. Reframe paper around field-consistent representation. Simplify noise modeling.

### Scenario D: No dimensions show significant gap

→ **Hypothesis invalidated.** The synthetic-field gap is not captured by these dimensions. Re-evaluate: is the failure coming from acquisition geometry, processing workflow, or other uncontrollable factors? This is the most important negative result to catch early.

---

## 6. Implementation Plan

### File Structure

```
field_consistent_denoiser/
├── src/
│   ├── data/
│   │   ├── download_f3.py         # F3 Block download & extraction
│   │   ├── generate_marmousi.py   # Marmousi synthetic data pipeline
│   │   └── noise_utils.py         # Noise extraction, injection, statistics
│   ├── profiling/
│   │   ├── amplitude_stats.py     # D1
│   │   ├── noise_spectrum.py      # D2
│   │   ├── fk_analysis.py         # D3
│   │   ├── dip_analysis.py        # D4
│   │   ├── coherence_analysis.py  # D5
│   │   ├── phase_analysis.py      # D6
│   │   └── gap_summary.py         # Aggregate results, generate figures
│   └── utils/
│       ├── segy_io.py             # SEG-Y reading utilities
│       └── visualization.py       # Common plotting functions
├── notebooks/
│   └── 01_domain_gap_profiling.ipynb  # Main profiling notebook
└── experiments/
    └── a0_profiling/
        ├── results/               # Output figures and tables
        └── config.yaml            # Profiling parameters
```

### Dependencies

```
numpy, scipy, matplotlib, seaborn
scikit-image (structure tensor, coherence)
obspy or segyio (SEG-Y reading)
tqdm (progress bars)
```

### Estimated runtime

- F3 block patch extraction: ~5 minutes
- Marmousi generation: ~10 minutes
- Per-dimension computation: ~2 minutes per dimension
- Full profiling pipeline: ~30 minutes total on CPU

---

## 7. Transition from A0 to A

If A0 confirms the gap (Scenario A or A+B):

1. The profiling results **define the experiment parameters for Phase A**:
   - Noise type levels (A1-A3) are calibrated to match observed field noise characteristics
   - The FK spectrum gap tells us which frequency-wavenumber regions need attention
   - The dip distribution gap tells us what structural complexity range to test

2. The profiling figures become **Section 2 of the paper**: "Analysis of the Synthetic-Field Domain Gap"

3. The gap metrics become **evaluation metrics** for the method: we can measure how much each innovation closes specific gap dimensions
