# Negative Results Log

## Phase 1 — FK Physical Constraints

**What we tried:** Three FK-based loss paradigms for ground-roll suppression under Noisier2Noise self-supervised training.

**What happened:** All three failed (negative contribution of -0.7 dB or worse).

**Why:** Synthetic ground-roll FK cone contained only ~7% energy — the FK mask had almost nothing to constrain. The physical constraint was not "wrongly designed", it was "data-misaligned". This failure directly motivated the GN+GR hypothesis and the shift from "FK as loss" to "FK as attention guidance".

**Lesson:** Physical constraints are only as good as the data they operate on. When synthetic noise doesn't match field noise, hard FK constraints are counterproductive. This informs the design principle: **FK should soft-guide attention, not hard-constrain loss.**

---

## Phase 3 — Early Fusion of FK/Dip

**What we tried:** Concatenating FK spectrum and Dip field as additional input channels (Early Fusion) in Restormer.

**What happened:** 5-9 dB degradation across all noise types (p=3.5×10⁻¹³). Strongest negative result in the project.

**Why (hypothesized, P3.5 to verify):** FK/Dip channels distort amplitude feature distributions, dilute attention specificity, or cause frequency-domain over-response.

**Lesson:** Wavefield priors should not participate in feature representation (input channels). They should guide feature selection (attention modulation).

---

## 2026-07-02 Code Audit — Bugs Found & Fixed

| Bug ID | Severity | Description | Fixed |
|--------|----------|-------------|-------|
| B1 | Critical | `_compute_fk_magnitude()` computed FFT on deep encoder features — FK had no physical meaning | ✅ |
| B2 | Critical | P4 screening used val_loss only, not composite score per GO/NO-GO | ✅ |
| B3 | Critical | P3.5 analysis zero-padded FK/Dip channels instead of computing real attributes | ✅ |
| B4 | Severe | `FieldNoiseGenerator.generate()` center-padded one 128×128 patch into full section | ⚠️ Needs data regen |
| B5 | Severe | Path mismatch: `marmousi_field` vs `marmousi_field_extracted` | ⚠️ Verify |
| B6 | Severe | P5 depth zone labels inverted (shallow ↔ deep) | ✅ |
| B7 | Medium | P4.5 training lacked AMP/clipping/scheduler → not comparable to P4 | ✅ |
| B9 | Medium | P4 screening had no seed control | ✅ |
| B10 | Medium | Dip computation used batch for-loop (inefficient, fragile) | ✅ |
| B11 | Low | `gr_suppression_ratio` duplicated in 3 files | ✅ |
| B12 | Low | Float32 eps too small in FK normalization (1e-10) | ✅ |
| B13 | Low | P5 checkpoint saved only state_dict (non-resumable) | ✅ |

---

## (Placeholder) P4 Candidate Failures

| Candidate | Outcome | Reason |
|-----------|---------|--------|
| A: Attention Bias | TBD | TBD |
| B: Attention Mask | TBD | TBD |
| C: FiLM Modulation | TBD | TBD |

---

## (Placeholder) P4.5 Loss Failures

| Loss config | Outcome | Reason |
|-------------|---------|--------|
| L_FK only | TBD | TBD |
| L_deep only | TBD | TBD |
| L_coherence only | TBD | TBD |
