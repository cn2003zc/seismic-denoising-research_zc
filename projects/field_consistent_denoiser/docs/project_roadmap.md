# Project Roadmap: Field-Consistent Seismic Denoiser

**Date:** 2026-06-30
**Target Journal:** IEEE TGRS / Geophysics (一区/二区)
**Estimated Total Duration:** 6–8 months
**Current Status:** Phase 0 Complete (Hypothesis + DataSpec + Profiling Code)

---

## Phase Dependency Graph

```
Phase 0 ✓   Hypothesis + DataSpec + Profiling Code
     │
Phase 1     Data Acquisition (C)
     │
Phase 2     Domain Gap Profiling (A0)  ←── Gating item: does the gap exist?
     │
     ├── Gap confirmed? ── YES ──→ Phase 3   Validation Experiment (A)
     │                                  │
     │                             Phase 4   Method Design (B)
     │                                  │
     │                             Phase 5   Full Experiments
     │                                  │
     │                             Phase 6   Paper Writing
     │
     └── Gap NOT confirmed? → RE-EVALUATE.  This is why we do A0 first.
```

---

## Phase 1: Data Acquisition (2 weeks)

### Objective
Acquire, preprocess, and standardize all datasets needed for the entire project.

### Tasks

| # | Task | Input | Output | Effort | Risk |
|---|------|-------|--------|--------|------|
| 1.1 | Download F3 Block from OpenDect/TerraNubis | Web download | `data/f3/seismic.sgy` + metadata | 1 day | Low: file is publicly available (~4 GB) |
| 1.2 | Write `src/data/download_marmousi.py` — generate Marmousi post-stack sections | Marmousi velocity model (public) | `data/marmousi/clean.npy` (nt×nx) | 1 day | Low: many open-source Marmousi implementatioins exist |
| 1.3 | Write `src/data/extract_field_noise.py` — extract noise patches from F3 using structure-oriented filter residual | F3 amplitude data | `data/f3/noise_bank.npy` (N×128×128 patches) | 2 days | Medium: need to verify noise extraction quality |
| 1.4 | Write `src/data/build_synthetic_noise.py` — generate Gaussian, Mixed, and Field-extracted noise variants for Marmousi | Marmousi clean + F3 noise bank | `data/marmousi/noisy_variants/` with 3 subdirectories | 2 days | Low |
| 1.5 | Write `src/data/build_patches.py` — extract 128×128 patches from all datasets, organize into train/val/test splits | All raw data | `data/patches/{synthetic,field}/{train,val,test}/` | 2 days | Medium: patch size and stride affect downstream results |
| 1.6 | Verify data integrity — check shapes, value ranges, NaN count, visualize random patches | All processed data | Data validation report | 1 day | Low |
| 1.7 | Search for and attempt to download OpenSeis-RAW dataset (NeurIPS 2025) | Web search + GitHub | `data/openseis_raw/` (if available) | 1 day | High: dataset may not be publicly released yet |

### Deliverables
- `data/f3/` — F3 Block in numpy format
- `data/marmousi/` — Marmousi clean + 3 noise variants
- `data/patches/` — Organized train/val/test splits
- `data/f3/noise_bank.npy` — Extracted field noise patches
- `notebooks/01_data_exploration.ipynb` — Data exploration and validation notebook

### Go/No-Go Criteria
- [ ] F3 Block successfully downloaded and readable
- [ ] Marmousi synthetic data generated correctly
- [ ] All data passes NaN/range checks
- [ ] Visual inspection confirms data quality

---

## Phase 2: Domain Gap Profiling (A0) — 3 weeks

### Objective
Run the 6-dimension profiling pipeline on synthetic vs. field data. This phase answers: **"Does the gap exist, and what does it look like?"**

### Tasks

| # | Task | Input | Output | Effort | Risk |
|---|------|-------|--------|--------|------|
| 2.1 | Write `notebooks/02_gap_profiling.ipynb` — notebook that loads data, runs `compare_domains()`, displays all figures | Phase 1 data + `src/profiling/` | First gap profiling results | 1 day | Low |
| 2.2 | Run profiling on 6 configurations: Synthetic-Clean vs Field (baseline), Synthetic-Gaussian vs Field, Synthetic-Mixed vs Field, Synthetic-FieldNoise vs Field, plus 2 representation variants | Phase 1 patches | 6 Gap Reports in `experiments/a0_profiling/` | 2 days compute + analysis | Medium: results may not show clear patterns |
| 2.3 | Analyze results: produce the Gap Index decay curve showing how GI changes from Synthetic-Gaussian → Synthetic-FieldNoise → Synthetic-FieldNoise+FK input | Gap Reports | `experiments/a0_profiling/gi_decay.pdf` | 2 days | Medium |
| 2.4 | Statistical analysis: for each dimension, compute effect sizes (Cohen's d, η²), confidence intervals, and write interpretation | Gap Reports | Statistical analysis summary | 2 days | Low |
| 2.5 | Write Gap Profiling Report (draft for paper Section 2) — figures, tables, narrative | All profiling results | `docs/gap_profiling_report.md` | 3 days | Low |
| 2.6 | **Decision point:** Review results. Does the gap exist? Are H1 and H2 supported? | Gap Report | Go/No-Go decision for Phase 3 | 1 day | **CRITICAL** |

### Deliverables
- `experiments/a0_profiling/` — 6+ Gap Report JSON files with per-dimension figures
- `experiments/a0_profiling/gi_decay.pdf` — Gap Index decay curve
- `experiments/a0_profiling/gap_summary.pdf` — Combined summary figure (from `report_generator.py`)
- `docs/gap_profiling_report.md` — Full profiling analysis (ready to adapt into paper Section 2)

### Go/No-Go Criteria

**Go** (proceed to Phase 3) if **≥4 of 6 dimensions show significant gap** (p < 0.01, Gap Metric > 0.3):
- Strong Go: all 6 dimensions significant → both H1 and H2 supported
- Conditional Go: only noise-related dimensions (D1-D3) significant → reframe paper around H1 only
- Conditional Go: only structure-related dimensions (D4-D6) significant → reframe paper around H2 only

**No-Go** (re-evaluate) if **≤2 dimensions show significant gap**:
- The synthetic-field gap may not be captured by these dimensions
- Possible causes: F3 data is too clean (dip-filtered); Marmousi is too simple; need different datasets
- Re-evaluate with OpenSeis-RAW or different field data before abandoning hypothesis

---

## Phase 3: Validation Experiment (A) — 4 weeks

### Objective
Run the 3×4 factorial experiment with a **fixed Restormer backbone** to test H1, H2, H3.

### Experimental Design

```
Factor A: Noise Type (3 levels)
  A1: Gaussian noise
  A2: Mixed synthetic noise (Gaussian + linear events + spikes)
  A3: Field-extracted noise

Factor B: Input Representation (4 levels)
  B1: Amplitude only
  B2: Amplitude + FK spectrum (2-channel)
  B3: Amplitude + Local Dip (2-channel)
  B4: Amplitude + FK + Dip (3-channel)

Total: 3 × 4 = 12 conditions
Architecture: Restormer (fixed, no modifications)
Training: 200 epochs, AdamW, cosine annealing
Evaluation: PSNR, SSIM on (a) synthetic test set, (b) field test set
Key metric: Domain Gap = Field_PSNR - Synthetic_PSNR
```

### Tasks

| # | Task | Input | Output | Effort | Risk |
|---|------|-------|--------|--------|------|
| 3.1 | Implement Restormer baseline (~300 lines PyTorch) — use existing open-source implementation, adapt input channel count per condition | Open-source Restormer | `src/models/restormer.py` | 3 days | Low |
| 3.2 | Write `src/experiments/train_val_experiment.py` — training loop, logging, checkpointing | Restormer code + data | Training pipeline | 3 days | Low |
| 3.3 | Write `src/experiments/build_experiment_matrix.py` — generate 12 config files for the 3×4 matrix | Experiment design | 12 config YAMLs in `experiments/a_validation/` | 1 day | Low |
| 3.4 | Run all 12 experiments (train + evaluate) | 12 configs | 12 model checkpoints + metrics | 5 days compute (RTX 3090/4090) | Low |
| 3.5 | Statistical analysis: two-way ANOVA (Factor A × Factor B) on Domain Gap metric | 12 result sets | ANOVA table + interaction plot | 2 days | Low |
| 3.6 | Write `docs/validation_experiment_report.md` — results, interpretation, confirmation/rejection of H1/H2/H3 | ANOVA results | Validation experiment report | 3 days | Low |
| 3.7 | **Decision point:** Confirm method design direction based on results | Experiment report | Design specification for Phase 4 | 1 day | **CRITICAL** |

### Deliverables
- `src/models/restormer.py` — Restormer baseline implementation
- `experiments/a_validation/` — 12 experiment configs, logs, checkpoints, metrics
- `experiments/a_validation/results_summary.csv` — All metrics in one table
- `experiments/a_validation/anova_interaction.pdf` — Key figure: interaction plot
- `docs/validation_experiment_report.md` — Full analysis

### Predicted Outcomes and Their Implications

| Outcome | Implication for Method Design |
|---------|------------------------------|
| Main effect A significant (A3 > A2 > A1) | H1 confirmed → Field-consistent noise modeling is a core component |
| Main effect B significant (B4 > B3,B2 > B1) | H2 confirmed → Multi-attribute input is essential |
| A×B interaction significant | H3 confirmed → Noise and representation adaptations are coupled → design joint, not sequential |
| A×B interaction NOT significant | H3 rejected → $G_N$ and $G_R$ are independent → sequential approach is valid |
| B4 shows super-additivity (B4 > B2+B3−B1) | Dip and FK are complementary → both should be included |
| B4 shows sub-additivity (B4 ≈ max(B2,B3)) | Dip and FK are redundant → choose the better one |

---

## Phase 4: Method Design (B) — 3 weeks

### Objective
Design the full method based on Phase 2 (gap characterization) and Phase 3 (what works).

The design is data-driven, not assumption-driven. The specific architecture choices depend on Phase 3 results.

### If H1+H2+H3 all confirmed (best case):

```
Method = Field-consistent Noise Generator
       + Field-prior Guided Attention (Dip + FK)
       + Noise-aware Domain Adaptation

Architecture options (decided in Phase 4):
  A) Diffusion Transformer (if noise modeling benefit is large)
  B) Restormer + Field-prior Attention (if representation benefit is large)
  C) UNet + Field-prior Attention + TTA (simpler, lower risk)
```

### Tasks

| # | Task | Effort |
|---|------|--------|
| 4.1 | Review Phase 2+3 results and decide final architecture | 2 days |
| 4.2 | Write `src/models/field_prior_attention.py` — Dip-guided Attention Bias module | 3 days |
| 4.3 | Write `src/models/fk_cross_attention.py` — FK-guided Cross-Attention module | 3 days |
| 4.4 | Write `src/models/field_consistent_denoiser.py` — Full model integrating noise modeling + field-prior attention + adaptation | 5 days |
| 4.5 | Write `src/training/` — Training pipeline with noise-aware loss, adaptation schedule | 3 days |
| 4.6 | Write `docs/method_design.md` — Design rationale, architecture diagram, loss functions | 3 days |

### Deliverables
- `src/models/field_consistent_denoiser.py` — Full method implementation
- `docs/method_design.md` — Design document with architecture diagrams

---

## Phase 5: Full Experiments — 6–8 weeks

### Objective
Comprehensive evaluation of the proposed method against baselines, with ablation studies.

### Baselines (minimum 8)

| Category | Methods |
|----------|---------|
| Traditional | f-k filtering, structure-oriented filtering |
| CNN-based | DnCNN, U-Net |
| Transformer-based | Restormer, SwinIR |
| Diffusion-based | DDPM, Diffusion Transformer (Zhao & Guo 2026) |
| Domain-adaptive | LTDD (Sang et al. 2026) — if code available |
| Foundation-model | VFM+LoRA (Zhao et al. 2026) — if code available |

### Experiments

| # | Experiment | Purpose |
|---|-----------|---------|
| 5.1 | **Main comparison**: Proposed vs. all baselines on Marmousi synthetic test set | Establish synthetic performance baseline |
| 5.2 | **Main comparison**: Proposed vs. all baselines on F3 field test set | Core result — field generalization |
| 5.3 | **Ablation — Noise**: Remove field-consistent noise (use Gaussian) | Quantify $G_N$ contribution |
| 5.4 | **Ablation — Dip Attention**: Remove dip-guided attention | Quantify dip contribution |
| 5.5 | **Ablation — FK Attention**: Remove FK-guided attention | Quantify FK contribution |
| 5.6 | **Ablation — Adaptation**: Remove noise-aware adaptation | Quantify adaptation contribution |
| 5.7 | **Ablation — Full strip**: Remove all three innovations, keep only Restormer | Baseline for innovation contribution |
| 5.8 | **Cross-survey generalization**: Train on F3, test on Stratton/Volve (if available) | Demonstrate generalization beyond training survey |
| 5.9 | **Noise robustness**: Test at 5 SNR levels (-10 to +10 dB) | Show robustness across noise regimes |
| 5.10 | **Gap Index tracking**: Measure GI at each innovation stage | Show progressive gap reduction (the "beautiful figure") |

### Deliverables
- `experiments/b_full_method/` — All experiment configs, logs, checkpoints
- `experiments/b_full_method/results_master.csv` — Complete results table
- All figures for the paper

---

## Phase 6: Paper Writing — 6–8 weeks (can overlap with Phase 5)

### Objective
Write, revise, and polish the paper.

### Paper Structure

| Section | Content | Based On |
|---------|---------|----------|
| Abstract | 200-word summary | Full paper |
| 1. Introduction | Problem: synthetic→field failure; Hypothesis: $G_N$+$G_R$ decomposition | Research Note I |
| 2. Domain Gap Analysis | 6-dimension profiling results, Gap Index | Phase 2 (A0) |
| 3. Method | Three principles → three innovations, architecture | Phase 4 |
| 4. Experiments | Main results, ablation, cross-survey, GI decay | Phase 5 |
| 5. Discussion | Limitations (uncontrollable factors, data dependency), future work | — |
| 6. Conclusion | Summary of findings | — |

### Tasks

| # | Task | Effort |
|---|------|--------|
| 6.1 | Write first draft of all sections | 3 weeks |
| 6.2 | Internal revision (self-review, lab colleague review) | 1 week |
| 6.3 | Polish figures: consistent style, high resolution, proper labels | 1 week |
| 6.4 | Second revision based on feedback | 1 week |
| 6.5 | Final proofread, reference check, formatting | 1 week |
| 6.6 | Submit | 1 day |

---

## Risk Register

| Risk | Probability | Impact | Mitigation |
|------|-----------|--------|------------|
| F3 data is too clean for meaningful gap profiling | Medium | High | Use pre-stack F3 if available; supplement with noisier field dataset from SEG Wiki |
| A0 profiling shows no significant gap | Low-Medium | **Fatal** | This is why we do A0 first — fail early. Re-evaluate datasets or hypothesis |
| OpenSeis-RAW not publicly available | Medium | Medium | F3 + Marmousi is a viable fallback; OpenSeis-RAW is nice-to-have |
| Phase 3 shows no interaction effect (H3 rejected) | Medium | Low-Medium | Simplifies the method story; sequential reduction still works |
| LTDD / VFM+LoRA code not available | High | Low | Re-implement from paper description; compare on reported metrics |
| Dip Attention doesn't improve results | Medium | Medium | Fall back to FK-only attention; reframe paper around frequency-domain prior |
| Paper scope too large for single submission | Medium | Medium | Split into two papers: (1) Gap Analysis + Profiling, (2) Method |
| Reviewer rejects $G_N$+$G_R$ decomposition as "not novel" | Low-Medium | High | Preempt with thorough competitive matrix analysis; cite LTDD/GSFM limitations |

---

## Timeline Summary

```
Month 1     Month 2     Month 3     Month 4     Month 5     Month 6     Month 7     Month 8
│           │           │           │           │           │           │           │
├─Phase 1──┤           │           │           │           │           │           │
│ Data     │           │           │           │           │           │           │
│          ├─Phase 2──┤           │           │           │           │           │
│          │ Profiling│           │           │           │           │           │
│          │   (A0)   ├─Phase 3──┤           │           │           │           │
│          │  ← GO?   │Valid. Exp│           │           │           │           │
│          │          │   (A)    ├─Phase 4──┤           │           │           │
│          │          │          │  Method  ├─Phase 5───────────────┤           │
│          │          │          │  Design  │ Full Experiments      │           │
│          │          │          │          │                       ├─Phase 6──┤
│          │          │          │          ├───Paper Writing (start)──────────┤
│          │          │          │          │           │           │  Submit   │
```

---

## What You Can Do Right Now

The code is ready. The next executable step is:

```
1. Download F3 Block from OpenDect
2. Generate Marmousi synthetic data
3. Run `compare_domains()` 
   → First Gap Report within 24 hours of having data
4. Decision: Go or No-Go for Phase 3
```

**Phase 2 (A0) is the gating item for the entire project.** Everything after it depends on what the gap profiling reveals.
