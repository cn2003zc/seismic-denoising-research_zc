# Research Note: On the Causes of Synthetic→Field Generalization Failure in Seismic Denoising

**Date:** 2026-06-30
**Status:** Working Draft — Hypothesis Validation
**Core Question:** Is there evidence that the Synthetic→Field generalization failure can be decomposed into **Noise Gap** and **Representation Gap**?

---

## 1. The Hypothesis

> The failure of synthetic-trained seismic denoising models to generalize to field data is not a monolithic "domain gap" but can be decomposed into two distinct, sequentially addressable components:
>
> - **Noise Gap ($G_N$)** : The mismatch between the noise distribution used in synthetic training (typically Gaussian or simple parametric) and the true noise distribution of field data (multi-type, non-stationary, physically structured).
> - **Representation Gap ($G_R$)** : The mismatch in signal representation — including amplitude statistics, waveform morphology, and geological complexity — between synthetic and field data, even when noise is removed.
>
> If this decomposition holds, then the domain gap can be systematically reduced by:
> 1. Closing $G_N$ through field-consistent noise modeling
> 2. Closing $G_R$ through seismic-prior-enriched input representation
> 3. Addressing the residual gap through noise-aware domain adaptation

---

## 2. Evidence for Noise Gap ($G_N$)

### 2.1 Direct Experimental Evidence

**Evidence #1 — Training on field noise dramatically outperforms synthetic training at low SNR**

Zhu, Li & Jin (2025) in *"Noise is All You Need: Rethinking the Value of Noise on Seismic Denoising via Diffusion Models"* conducted a direct comparison between models trained on synthetic noise and models trained on field-extracted noise:

| Training Strategy | CC at −10 dB SNR | CC at −20 dB SNR |
|-------------------|------------------|-------------------|
| Conventional (synthetic noise) | 0.24 | 0.22–0.24 |
| **Train-on-Noise (field noise)** | **0.54** | **0.45** |

The 2.25× improvement at −10 dB is direct evidence that noise distribution mismatch alone — not architecture, not training strategy — accounts for a large fraction of the generalization failure.

**Evidence #2 — Field-noise augmentation consistently beats synthetic noise**

Zhang, Borisov, Abbasi et al. (2025, *Geophysical Journal International*) compared three training strategies for seismic inversion: (a) no noise, (b) white noise augmentation, (c) field-extracted noise augmentation (400 noise samples/shot, 3 noise levels). Key finding:

> "Training with field noise augmentation allowed the ML model to generalize better to real conditions... The noise-augmented model that performed worse on the synthetic test set delivered **better quantitative results (lower RMSE) on real field data**."

This counter-intuitive result — worse synthetic test performance but better field performance — demonstrates that synthetic noise evaluation is not just noisy, but *misleading*: it proxies for a distribution fundamentally different from the target.

**Evidence #3 — Compound/mixed noise training acts as implicit regularizer for OOD generalization**

Alsinan, Makarenko, Liu, Aldawood & Hoteit (2026, *Journal of Geophysical Research: Machine Learning and Computation*) conducted a systematic study on noise variability in *"Should all Noises Be Treated Equally: Impact of Input Noise Variability on Neural Network Robustness"*:

- Constructed a **robustness matrix** mapping training noise configurations to generalization across unseen noise scenarios
- **Larger noise scales** during training boost OOD generalization
- **Compound/mixed noise training** mitigates weaknesses of single-noise-type training
- Effective alignment between noise type and task complexity is critical

**Evidence #4 — Static synthetic databases introduce domain bias**

Torres-Quintero et al. (2025, *The Leading Edge*) explicitly state:

> "Typically, static databases are used for training, introducing domain bias, and limiting adaptability to new noise poststack patterns."

Their solution — dynamic database generation + neural style transfer — was motivated by the observation that even sophisticated architectures fail when training noise patterns don't match field noise patterns.

### 2.2 Convergent Signal

Four independent groups (Zhu et al., Zhang et al., Alsinan et al., Torres-Quintero et al.), using different architectures (diffusion, CNN, Transformer-based), different tasks (denoising, inversion, first-break picking), and different datasets (DAS-VSP, surface seismic, SWD), all converge on the same finding: **noise distribution mismatch alone is a primary cause of generalization failure**.

### 2.3 What This Means for the Hypothesis

The evidence strongly supports that $G_N$ is real, measurable, and independently actionable. A model that closes $G_N$ alone (e.g., by training on field-consistent noise) can achieve substantial improvements in field generalization without any architectural changes.

---

## 3. Evidence for Representation Gap ($G_R$)

### 3.1 Direct Experimental Evidence

**Evidence #5 — Normalization-driven domain shift causes catastrophic forgetting**

Quesada, Chowdhury, Prabhushankar & AlRegib (2025, IMAGE/SEG) in *"Synthetic Pretraining is Not Enough: Domain Shift Through Normalization"* quantified the representation gap through statistical profiling:

| Dataset | Standard Deviation | Type |
|---------|-------------------|------|
| Synthetic | 1.052 | Training source |
| CRACKS | 1.149 | Field (close to synthetic) |
| **Thebe Gas Field** | **0.124** | **Field (far from synthetic)** |

Key finding: fine-tuning a synthetic-pretrained model on Thebe caused **up to 75% DICE score drop** on source-domain data — catastrophic forgetting driven by representation statistics, not noise.

> "Domain shift is driven by data distribution differences, not just feature learning... Proper normalization techniques before training can reduce domain shift and improve model generalization."

This is evidence for $G_R$ being *distinct* from $G_N$: even if noise were perfectly matched, the amplitude/intensity distribution gap would still cause degradation.

**Evidence #6 — Waveform morphology gap exists independent of noise**

LTDD (Sang, Li, Zhang & Guo, 2026, *Knowledge-Based Systems*) explicitly identifies two separate gap components:

> "Discrepancies in **waveform** and **noise distributions** between synthetic and real data introduce a domain shift that can undermine the reliability of the reconstructed data."

Their SCSA (Sparse Cross-domain Structural Alignment) targets structural relationships in latent space rather than full distribution matching, suggesting that structural/representational features need different alignment strategies than noise features.

**Evidence #7 — Domain adaptation that ignores representation gap fails**

The large-scale benchmark study (Quesada et al., 2025, *IEEE Access*) on 200+ models across 8 architectures × 3 datasets found:

> "Domain adaptation methods outperform fine-tuning when domain gap is **large**; they underperform when domain gap is **small**."

This non-linear relationship suggests that when $G_R$ is large, simple feature adaptation cannot bridge it — a more fundamental representational alignment is needed.

**Evidence #8 — Multi-attribute representation improves domain transfer**

3D SeisSeg-CL (2026, *Expert Systems with Applications*) integrated dip-curvature-amplitude attributes into a domain-adaptive segmentation framework. The use of seismic-specific attributes (dip, curvature) as additional input channels — rather than amplitude alone — improved cross-domain IoU to 91.7% on F3 and L3 field surveys with only 1/32 synthetic labels.

### 3.2 Convergent Signal

The representation gap is more subtle than the noise gap, but the evidence converges on three sub-components:

| Sub-component | Evidence Paper | Manifestation |
|---------------|---------------|---------------|
| **Amplitude statistics** | Quesada et al. (2025) | std mismatch (0.124 vs 1.052) causes catastrophic forgetting |
| **Waveform morphology** | LTDD (Sang et al., 2026) | Synthetic data lacks realistic reflectivity and source signatures |
| **Geological complexity** | 3D SeisSeg-CL (2026) | Dip/curvature attributes improve cross-domain representation |

### 3.3 What This Means for the Hypothesis

The evidence supports that $G_R$ exists and is distinct from $G_N$. However, the evidence for $G_R$ is less directly quantified than for $G_N$. While $G_N$ has been isolated through controlled experiments (training on synthetic vs. field noise, holding architecture constant), $G_R$ has mostly been studied through the lens of domain adaptation strategies, not through direct ablation of representational components.

---

## 4. Evidence That Both Gaps Interact (Not Additive)

**Evidence #9 — The coupled nature of the gap**

GSFM (Cheng, Harsuko & Alkhalifah, 2025, *Surveys in Geophysics*) found that:

> "Traditional pre-training + fine-tuning paradigms have generalization limitations on field data. Our iterative fine-tuning approach addresses these limitations."

The need for *iterative* fine-tuning (rather than one-shot adaptation) suggests that noise and representation adaptation interact — closing one gap changes the optimal strategy for closing the other.

**Evidence #10 — Noise statistics and signal features become entangled**

LTDD (Sang et al., 2026) warns:

> "Under strongly non-stationary noise, aligning marginal distributions naively confuses domain-specific noise statistics with transferable signal features, distorting signal structures."

This entanglement is the core challenge: $G_N$ and $G_R$ are not independent. A model that learns to separate them has a fundamental advantage over models that treat domain gap as a monolithic problem.

---

## 5. Summary of Evidence Quality

| Claim | Evidence Level | Key Citations | Confidence |
|-------|---------------|---------------|------------|
| $G_N$ exists and is independently measurable | **Strong** — Direct ablation | Zhu et al. (2025), Zhang et al. (2025), Alsinan et al. (2026) | ⭐⭐⭐⭐⭐ |
| Closing $G_N$ improves field generalization | **Strong** — Controlled experiments | Zhu et al. (2025): 2.25× CC improvement | ⭐⭐⭐⭐⭐ |
| $G_R$ exists (amplitude statistics mismatch) | **Strong** — Quantitative profiling | Quesada et al. (2025): std 0.124 vs 1.052 | ⭐⭐⭐⭐⭐ |
| $G_R$ exists (waveform morphology mismatch) | **Moderate** — Observed but not isolated | LTDD (2026), GSFM (2025) | ⭐⭐⭐⭐ |
| $G_R$ can be reduced by multi-attribute input | **Moderate** — Promising but limited studies | 3D SeisSeg-CL (2026) | ⭐⭐⭐ |
| $G_N$ and $G_R$ interact non-additively | **Moderate** — Observed, not formally proven | LTDD (2026), GSFM (2025) | ⭐⭐⭐ |
| Closing both gaps is sufficient for field generalization | **Unproven** — No paper has attempted this | — | ⭐⭐ |

---

## 6. What Remains Unproven

Three key questions are not yet answered by the literature:

### Q1: What is the relative contribution of $G_N$ vs $G_R$?

No paper has performed a factorial experiment: (synthetic noise vs. field noise) × (amplitude-only vs. multi-attribute input). Without this, we cannot say whether $G_N$ explains 70% or 30% of the total gap.

### Q2: Does closing $G_N$ + $G_R$ reduce the need for domain adaptation?

If the hypothesis is correct, a model trained on field-consistent noise with a seismic-prior-enriched representation should require minimal or no explicit domain adaptation. This has never been tested.

### Q3: Is the decomposition generalizable across noise types and geological settings?

Existing evidence comes from disparate studies with different datasets, architectures, and tasks. No single study has validated the $G_N$+$G_R$ decomposition on a unified benchmark.

---

## 7. Proposed Validation Experiment

A small-scale experiment to test the core hypothesis before committing to the full three-innovation framework:

### Experimental Design

```
Factor A: Noise Type (3 levels)
  A1: Gaussian noise (baseline — large G_N)
  A2: Mixed synthetic noise (Gaussian + linear events + spikes — medium G_N)
  A3: Field-extracted noise statistics (physics-consistent — small G_N)

Factor B: Input Representation (2 levels)
  B1: Amplitude only (baseline — large G_R)
  B2: Amplitude + FK spectrum (reduced G_R)

Total: 3 × 2 = 6 conditions
```

### Dependent Variables

- **Synthetic test set performance** (PSNR, SSIM)
- **Field test set performance** (PSNR, SSIM — on F3 or OpenSeis-RAW)
- **Domain gap metric** = Field PSNR − Synthetic PSNR (lower is better)
- **FK spectrum similarity** between denoised output and clean reference

### Architecture

Fixed across all conditions: a simple Restormer or U-Net backbone (not the proposed model — to isolate gap effects from architectural innovation).

### Predicted Outcomes

If the hypothesis is correct:
1. Main effect of Factor A: A3 > A2 > A1 on field performance
2. Main effect of Factor B: B2 > B1 on field performance
3. **Interaction effect** (critical): The benefit of B2 (FK input) is larger when $G_N$ is already reduced (A3) — because the remaining gap is dominated by $G_R$, which B2 targets
4. The **domain gap metric** shrinks most under A3+B2

### Feasibility

- **Dataset:** Netherlands F3 Block (public, via OpenDect) or OpenSeis-RAW
- **Compute:** Single GPU (RTX 3090/4090), ~2-3 days total training
- **Code:** ~500 lines of PyTorch, building on existing Restormer/U-Net implementations

---

## 8. Conclusion: Is the Hypothesis Viable?

### Answer: Yes, with strong caveats.

**What is well-supported:**
- $G_N$ (noise gap) is real, independently measured, and actionable → **High confidence**
- Closing $G_N$ alone significantly improves field generalization → **High confidence**
- $G_R$ (representation gap) exists as a distinct component → **High confidence**

**What is plausible but unproven:**
- $G_N$ and $G_R$ are the *primary* components of the domain gap (there may be others, e.g., acquisition geometry gap, processing workflow gap)
- Closing both gaps is *sufficient* for robust generalization
- The decomposition is clean enough to structure a three-innovation framework

**What is the key risk:**
The interaction effect (Evidence #9–#10) could be stronger than anticipated. If closing $G_N$ changes the feature distribution in ways that make $G_R$ harder to close, the sequential "Noise → Representation → Adaptation" story becomes less clean. The alternative is that noise and representation adaptations must be done jointly, which would require a different framework.

### Recommended Next Step

**Run the validation experiment (Section 7) before committing to the full three-innovation design.** This costs 2-3 days of GPU time and provides empirical evidence for the core scientific claim. If the predicted interaction pattern emerges (A3+B2 achieves the smallest domain gap), the hypothesis is validated and the three-innovation framework has a solid foundation. If not, the results will reveal the actual structure of the domain gap, guiding a corrected framework.

---

## References

1. Zhu, D., Li, P. & Jin, G. (2025). "Noise is All You Need: Rethinking the Value of Noise on Seismic Denoising via Diffusion Models." *arXiv:2509.03629*.

2. Zhang, Y., Borisov, D., Abbasi, S. et al. (2025). "Improving Machine Learning Seismic Inversion with Noise-Augmented Training Data Sets." *Geophysical Journal International*, ggaf429.

3. Alsinan, S., Makarenko, M., Liu, S., Aldawood, A. & Hoteit, I. (2026). "Should all Noises Be Treated Equally: Impact of Input Noise Variability on Neural Network Robustness." *Journal of Geophysical Research: Machine Learning and Computation*, 3(1), e2025JH000968.

4. Torres-Quintero et al. (2025). "Poststack Seismic Data Denoising via Dynamic Guided Learning." *The Leading Edge*, 44(9), 692–704.

5. Quesada, J., Chowdhury, P., Prabhushankar, M. & AlRegib, G. (2025). "Synthetic Pretraining is Not Enough: Domain Shift Through Normalization." *IMAGE 2025 (AAPG/SEG)*.

6. Sang, Y., Li, S., Zhang, X. & Guo, H. (2026). "Latent Transformer Diffusion Domain-adaptive Network for Cross-domain Seismic Data Reconstruction." *Knowledge-Based Systems*.

7. Cheng, S., Harsuko, R. & Alkhalifah, T. (2025). "A Generative Foundation Model for an All-in-One Seismic Processing Framework." *Surveys in Geophysics*, 46, 1173–1215.

8. 3D SeisSeg-CL (2026). "Hierarchical Clustering and Field Seismic Guided Contrastive Learning for Robust Salt Body Segmentation." *Expert Systems with Applications*.

9. Quesada, J. et al. (2025). "A Large-Scale Benchmark on Geological Fault Delineation Models." *IEEE Access*.

10. Alsinan, S. et al. (2026). "Should all Noises Be Treated Equally." *JGR: Machine Learning and Computation*, 3(1).
