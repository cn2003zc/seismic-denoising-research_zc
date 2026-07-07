# Step C: Benchmark Data Assessment

**Date:** 2026-06-30
**Status:** Complete
**Goal:** Identify and document accessible datasets for: (1) Domain Gap Profiling (A0), (2) Validation Experiment (A), (3) Final Method Evaluation (B)

---

## 1. Data Requirements by Phase

| Phase | Synthetic Data | Field Data | Ground Truth Needed? |
|-------|---------------|------------|---------------------|
| A0 (Gap Profiling) | ✅ Clean synthetic records | ✅ Raw/noisy field records | ✗ (comparing distributions, not denoising) |
| A (Validation Experiment) | ✅ Clean + controlled noise injection | ✅ Noisy field | ✅ For synthetic test (we have it); not for field (unsupervised eval) |
| B (Full Method) | ✅ Clean + field-consistent noise | ✅ Field for final test | ✅ For synthetic; not for field |

---

## 2. Datasets Assessed

### 2.1 Netherlands F3 Block

| Attribute | Detail |
|-----------|--------|
| **Type** | 3D marine seismic (North Sea, 1987) |
| **Dimensions** | 16 km × 24 km (~384 km²) |
| **Grid** | 649 inlines × 900 crosslines, 25m × 25m bin spacing |
| **Temporal sampling** | 4 ms |
| **Record length** | 1848 ms |
| **Format** | SEG-Y (available in multiple versions) |
| **Access** | Free download via [OpenDect OSR](https://opendtect.org/osr/pmwiki.php/Main/NetherlandsOffshoreF3BlockComplete4GB) or [TerraNubis](https://terranubis.com/datainfo/F3-Demo-2023) |
| **Size** | ~4 GB (complete), ~700 MB (demo version) |
| **Processing state** | Dip-steered median filter applied in the OpenDect version. "Raw" pre-stack version may also be available. |
| **Known noise types** | Residual multiples, random noise, acquisition footprint |
| **Fault/horizon labels** | Available via facies benchmark (Alaudah et al., 2019, Zenodo `3755060`) |

**Assessment for our use case:**

| Phase | Suitability | Notes |
|-------|------------|-------|
| A0 | ✅ Excellent | Post-stack amplitude volumes directly comparable to synthetic post-stack data |
| A | ✅ Good | Can use the dip-filtered version as pseudo-clean, re-inject noise, and test denoising |
| B | ⚠️ Partial | No true "clean" ground truth. Must evaluate via: (a) noise residual analysis, (b) FK spectrum comparison, (c) horizon/fault preservation scores using available labels |

**Key limitation:** The F3 data as distributed has already been dip-filtered. For A0 profiling, we need the **least-processed** version possible to observe true noise characteristics. Options:
- Check if OpenDect provides a pre-filter version
- Use pre-stack gathers (if available) to extract noise windows
- Supplement with another dataset that has raw field noise

### 2.2 Marmousi Model

| Attribute | Detail |
|-----------|--------|
| **Type** | 2D synthetic (complex structural model) |
| **Dimensions** | ~9.2 km × 3 km |
| **Access** | Widely available (SEG, Madagascar, multiple GitHub repos) |
| **Ground truth** | ✅ Exact velocity model; clean synthetic seismograms computable |
| **Usage in our project** | Controlled synthetic experiments in Phase A |

**Assessment:**

| Phase | Suitability | Notes |
|-------|------------|-------|
| A0 | ✅ Good | Provides baseline synthetic statistics for comparison |
| A | ✅ Excellent | Perfect ground truth; can systematically add different noise types |
| B | ✅ Good | Synthetic validation; needs to be complemented with field data |

### 2.3 OpenSeis-RAW (NeurIPS 2025)

| Attribute | Detail |
|-----------|--------|
| **Author** | Takayuki Shinohara |
| **Venue** | NeurIPS 2025 (San Diego) |
| **Description** | Two-tier public benchmark: open field surveys + high-fidelity synthetic surveys |
| **Tasks defined** | Denoising, deghosting, multiple suppression, interpolation, velocity analysis, migration |
| **Key feature** | Hidden test split for leaderboard-style benchmarking; standardized metrics |
| **Access** | ⚠️ Not yet verified — need to locate repository (GitHub, project website) |

**Assessment:**

| Phase | Suitability | Notes |
|-------|------------|-------|
| A0 | ✅ If accessible | Would provide matched synthetic-field pairs |
| A | ✅ If accessible | Designed for reproducible benchmarking with defined protocols |
| B | ✅ If accessible | Leaderboard evaluation adds credibility |

**Action item:** Contact author or locate GitHub repository. This dataset, if available, would be the **ideal primary benchmark** for the project.

### 2.4 SEG Wiki Open Data Repository

| Attribute | Detail |
|-----------|--------|
| **URL** | https://wiki.seg.org/wiki/Open_data |
| **Contents** | Curated list of ~50+ open seismic datasets (2D, 3D, VSP, DAS, passive) |
| **Notable entries** | - SEG/EAGE Salt and Overthrust (synthetic)<br>- SEAM Phase I (VSP, synthetic)<br>- Poseidon 2D (field, Australia)<br>- Stratton 3D (field, Texas)<br>- Volve 3D (field, North Sea) |
| **Assessment** | Good for supplementary field data; most lack denoising-specific ground truth |

---

## 3. Recommended Data Strategy

### Tier 1: Primary Benchmark — F3 Block

**Rationale:** Most accessible, well-documented, widely cited in literature (enables comparison).

**For A0 profiling:**
- Download the least-processed F3 version from OpenDect
- Extract amplitude statistics, FK spectra, dip fields, coherence maps
- Compare against: (a) Marmousi synthetic, (b) F3 after additional noise injection

**For Phase A validation:**
- Use the dip-filtered F3 as a "pseudo-clean" reference
- Inject 3 types of noise (Gaussian, mixed synthetic, field-extracted residual)
- Evaluate PSNR/SSIM against pseudo-clean
- Also evaluate on truly noisy field patches (unsupervised metrics: FK similarity, lateral coherence)

**For Phase B final evaluation:**
- Full method vs. baselines on field patches
- Metrics: noise residual analysis, horizon continuity (using facies labels), FK spectrum quality
- If OpenSeis-RAW becomes available, use it as the primary leaderboard

### Tier 2: Synthetic Validation — Marmousi

**Rationale:** Perfect ground truth for controlled experiments.

**For Phase A:**
- Generate clean Marmousi post-stack sections
- Add 12 noise configurations (3 noise types × 4 input representations — though input representation doesn't change the data, only how we feed it)
- Train and evaluate with full ground truth

### Tier 3: Supplementary Field — SEG Open Data

**Rationale:** Test generalization across different geological settings.

**Candidate:** Stratton 3D (Texas, fluvial-deltaic) or Volve (North Sea, similar to F3)

---

## 4. Action Items

| # | Action | Priority | Status |
|---|--------|----------|--------|
| 1 | Download F3 Block from OpenDect/TerraNubis | 🔴 High | ⬜ Pending |
| 2 | Verify OpenSeis-RAW access (search GitHub, contact author) | 🔴 High | ⬜ Pending |
| 3 | Prepare Marmousi synthetic data pipeline | 🟡 Medium | ⬜ Pending |
| 4 | Download supplementary field dataset from SEG Wiki | 🟢 Low | ⬜ Pending |
| 5 | Build data loading utilities in `src/data/` | 🔴 High | ⬜ Pending |

---

## 5. Estimated Timeline

| Step | Effort |
|------|--------|
| Data download and format conversion | 1 day |
| Build synthetic data generation pipeline (Marmousi + noise injection) | 1-2 days |
| Build field data preprocessing pipeline (F3 patch extraction) | 1 day |
| **Total Step C** | **3-4 days** |
