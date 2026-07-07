# Research Note (Part II): Natural Solution — Deriving Method from Hypothesis

**Date:** 2026-06-30
**Status:** Working Draft
**Core Question:** If the $G_N$+$G_R$ hypothesis is correct, what method does it naturally imply?

---

## 0. The Principle: Method Follows Hypothesis

A common failure pattern in seismic deep learning papers:

```
选网络 → 找理由 → 凑创新点
Transformer → "全局感受野" → 改Attention
```

The alternative, for a top-journal paper:

```
科学假设 → 推导约束条件 → 满足约束的最简方法
G_N + G_R → 三个设计原则 → 满足原则的具体实现
```

This note derives the method from the hypothesis, not the other way around.

---

## 1. The Refined Hypothesis

### 1.1 Domain Gap Decomposition (Revised per feedback)

The domain gap between synthetic training data $\mathcal{D}_S$ and field test data $\mathcal{D}_F$ contains both uncontrollable and controllable factors:

$$\mathcal{G}_{\text{total}} = \mathcal{G}_{\text{uncontrollable}} \oplus \mathcal{G}_{\text{controllable}}$$

where:

- **$\mathcal{G}_{\text{uncontrollable}}$** : Acquisition geometry, source/receiver configuration, processing workflow, migration artifacts. These factors are survey-specific and cannot be modified without re-acquisition.

- **$\mathcal{G}_{\text{controllable}}$** : Factors that can be addressed at the data generation, model input, or training strategy level. We hypothesize that this contains **two dominant sub-components**:

$$\mathcal{G}_{\text{controllable}} \supset \{G_N, G_R\}$$

where **$G_N$ (Noise Gap)** and **$G_R$ (Wavefield Representation Gap)** are hypothesized to be the dominant controllable factors.

### 1.2 Scientific Hypotheses

| Hypothesis | Statement | Testable Prediction |
|-----------|-----------|-------------------|
| **H1** | Noise distribution mismatch is the dominant cause of synthetic-to-field generalization failure | Training with field-consistent noise yields larger field PSNR improvement than any architecture change with Gaussian noise |
| **H2** | Field-consistent input representations preserve transferable seismic structures better than amplitude-only representations | Multi-attribute input reduces cross-domain feature divergence compared to amplitude-only input, controlling for noise type |
| **H3** | Jointly reducing $G_N$ and $G_R$ is more effective than treating domain adaptation as a standalone post-hoc correction | A model that integrates noise-respecting training with field-consistent input outperforms a model that applies UDA to an amplitude-only, Gaussian-trained baseline |

### 1.3 Definition of $G_R$: Field-consistent Representation Gap

The field-consistent representation gap includes:

$$G_R = \{ \text{Amplitude statistics}, \text{Local dip}, \text{Instantaneous phase}, \text{Instantaneous frequency}, \text{Coherence}, \text{FK spectrum} \}$$

These are **computable from any seismic image** (synthetic or field) and capture the geometric, kinematic, and dynamic properties of the wavefield — not "geological complexity" which is a target property rather than a representational one.

---

## 2. From Hypothesis to Design Principles

If H1–H3 are correct, the method must satisfy three design principles. Each principle is a direct logical consequence of one hypothesis.

### Principle 1 (from H1): Noise-Respecting Data Generation

> The training data generation process must be informed by the statistical properties of real field noise, not by parametric assumptions.

**What this rules out:**
- Gaussian noise with hand-tuned variance (the default in 95% of papers)
- Single-type noise injection (e.g., only random noise)
- Training noise distributions that are never validated against field noise statistics

**What this implies:**
- Extract noise statistics (FK energy distribution, temporal correlation, spatial coherence) from field data
- Build a noise generator parameterized by these statistics
- Generate training pairs where noise is sampled from this field-consistent distribution

**Note:** This is NOT "physics-consistent" because electrical noise, spike noise, and acquisition footprint are not governed by wave-equation physics. "Field-consistent" is the accurate term.

### Principle 2 (from H2): Field-consistent Input Representation

> The model input must include multiple seismic attributes that together capture the geometric, kinematic, and dynamic properties of the wavefield.

**What this rules out:**
- Amplitude-only input (the default in 20/20 papers surveyed)
- Single auxiliary channel (e.g., CWT as in PDDNet — useful but insufficient)
- Learned representations that are not grounded in seismic attributes

**What this implies:**
- Input is a multi-channel tensor: $\mathbf{X} = [\mathbf{A}, \mathbf{D}, \mathbf{\Phi}, \mathbf{C}, \mathbf{F}]$ where $\mathbf{A}$ = amplitude, $\mathbf{D}$ = local dip, $\mathbf{\Phi}$ = instantaneous phase, $\mathbf{C}$ = coherence, $\mathbf{F}$ = FK spectrum
- These attributes are computed deterministically from the amplitude data — they add no new data requirements
- The network architecture must be capable of fusing heterogeneous attribute types (not just stacking channels)

### Principle 3 (from H3): Coupled Noise-Representation Adaptation

> Domain adaptation should be conditioned on estimated noise characteristics and guided by wavefield structure, not applied as a generic distribution-matching objective.

**What this rules out:**
- Generic UDA (MMD, adversarial alignment) applied as a black box
- Domain adaptation that treats all field samples identically
- Adaptation that ignores noise-type-specific behavior

**What this implies:**
- Noise type is estimated per field sample (or per patch) before adaptation
- Adaptation strength/strategy is conditioned on the estimated noise characteristics
- Structural consistency (dip, coherence) is used as a self-supervision signal during adaptation

---

## 3. From Principles to Architecture: The Natural Solution

### 3.1 What the Hypothesis Does NOT Dictate

The hypothesis is about **causes of failure**, not about specific network architectures. The following are implementation choices, not implications of the hypothesis:

- Whether to use Transformer or CNN backbone → **not dictated**
- Whether to use diffusion or direct regression → **not dictated**
- Whether to use attention gates, skip connections, etc. → **not dictated**

This is intentional. The contribution is the framework (why this method works), not the specific module (what the module is).

### 3.2 Three Implementations That Satisfy the Principles

Each implementation below is one valid way to satisfy Principles 1–3. They differ in complexity, novelty, and risk.

#### Option A: Minimalist (Lowest Risk, Easiest to Validate)

```
Principle 1 (Noise-Respecting Data):
  → Extract noise patches from field data before first arrivals
  → Build empirical noise distribution (FK + temporal statistics)
  → Sample from this distribution during training

Principle 2 (Wavefield-Aware Input):
  → 4-channel input: [Amplitude, Local Dip, FK Spectrum, Instantaneous Phase]
  → Use existing Restormer/UNet with first-layer channel expansion
  → No architectural change — only input dimension change

Principle 3 (Coupled Adaptation):
  → Estimate noise type per test patch (FK energy in ground-roll band vs. random)
  → Noise-conditioned fine-tuning: different augmentation for different noise regimes
```

**Pros:** Minimal implementation risk. Tests the hypothesis cleanly — if this works, the hypothesis is validated regardless of architecture.
**Cons:** Method novelty is limited to the input representation and noise modeling, not the network.
**Target journal:** Geophysics / JGE (二区)

#### Option B: Seismic Prior-Integrated (Balanced Novelty and Risk)

```
Principle 1 (Noise-Respecting Data):
  → Field noise FK-spectrum statistical model
  → Parameterized noise generator (Ground-roll: V_f, α, f_dominant;
    Random: σ²(ω); Spike: rate, amplitude_distribution)
  → Training pairs generated with mixed noise from this parameterization

Principle 2 (Wavefield-Aware Input):
  → 5-channel input: [Amplitude, Dip, FK, Phase, Coherence]
  → Dip-Guided Cross-Attention:
      - Compute Structure Tensor → Local Dip field
      - Dip field → Anisotropic Attention Bias
      - Attention沿层位方向增强，垂直层位方向抑制
  → FK Cross-Attention:
      - FK spectrum → Energy Map
      - Energy Map → Channel Attention weights
      - 频域高能区（面波频带）→ 降低对应通道权重

Principle 3 (Coupled Adaptation):
  → Noise-aware Teacher-Student:
      - Teacher: trained on synthetic with field-consistent noise
      - Student: adapted to field data
      - Adaptation loss weighted by noise-type confidence:
        L_adapt = w_random·L_random + w_groundroll·L_groundroll + ...
```

**Pros:** Field-prior Guided Attention (Dip + FK) are the two "genuine gaps" identified in the competitive matrix. Coupled with noise-aware adaptation, this forms a coherent story.
**Cons:** More implementation complexity. Dip Attention may not work as expected — needs empirical validation.
**Target journal:** IEEE TGRS / Geophysics (一区/二区)

#### Option C: Wavefield Foundation Representation (Highest Novelty, Highest Risk)

```
Principle 1 (Noise-Respecting Data):
  → Same as Option B

Principle 2 (Wavefield-Aware Input):
  → Learn a universal Wavefield Representation Encoder:
      - Input: {Amplitude, Dip, FK, Phase, Coherence}
      - Self-supervised pretraining on synthetic data
      - Representation should be:
        (a) noise-invariant (same clean structure → same latent code regardless of noise)
        (b) structure-preserving (fault, horizon, channel are distinguishable in latent space)
        (c) cross-domain transferable (synthetic latent codes ≈ field latent codes for similar structures)

Principle 3 (Coupled Adaptation):
  → The pretrained Wavefield Encoder is frozen
  → A lightweight Denoising Decoder is adapted to field data
  → Noise-type embedding modulates the decoder (not the encoder)
  → This naturally satisfies H3: GN is reduced by field-consistent training noise,
    GR is reduced by field-consistent pretraining
```

**Pros:** This is the "Foundation Model" approach — the encoder can be reused for interpolation, super-resolution, etc. The noise-type-conditioned decoder is a natural implementation of H3.
**Cons:** Pretraining requires large synthetic dataset. Conceptually closest to GSFM (Cheng et al., 2025) and SFM (Sheng et al., 2025), but differentiated by the multi-attribute input + noise-conditioned adaptation.
**Target journal:** IEEE TGRS / Surveys in Geophysics (一区)

---

## 4. Recommended Path: Option B

### Rationale

| Criterion | Option A | Option B | Option C |
|-----------|----------|----------|----------|
| Directly tests H1–H3 | ✅ | ✅ | ✅ |
| Contains genuine novelty gaps | ⚠️ Limited | ✅ Dip+FK Attention | ✅ Foundation approach |
| Implementation feasibility (6 months) | ✅ Trivial | ✅ Feasible | ⚠️ High |
| Differentiated from LTDD, GSFM, Zhao et al. | ⚠️ Weakly | ✅ Strongly | ✅ Strongly |
| Risk of negative result | Low | Medium | High |
| Journal potential | 二区 | 一区/二区 | 一区 |

Option B hits the sweet spot: the Field-prior Guided Attention (Dip + FK) is **genuinely novel** (validated by competitive matrix), it is a **natural consequence** of H2 (field-consistent representation), and the noise-aware adaptation is a **natural consequence** of H3 (coupled reduction).

Option C is the long-term play — it's what this work would evolve into for a follow-up paper, once the $G_N$+$G_R$ framework is validated.

---

## 5. The Three-Innovation Mapping (Final Version)

After the above derivation, the three innovations map naturally to the three hypotheses:

```
Scientific Hypothesis              Design Principle              Implementation
─────────────────────────────────────────────────────────────────────────────
H1: Noise mismatch dominates  →  Principle 1:               →  Innovation ①
    synthetic→field failure       Noise-Respecting              Field-consistent
                                  Data Generation               Noise Modeling

H2: Field-consistent            →  Principle 2:               →  Innovation ②
    representations preserve      Field-consistent              Field-prior Guided
    transferable structures       Input Representation         Attention

H3: Joint reduction >          →  Principle 3:               →  Innovation ③
    standalone UDA                Coupled Noise-               Noise-aware
                                  Representation               Domain Adaptation
                                  Adaptation
```

Each innovation is not an independent module — it is a **necessary consequence** of one hypothesis. The three hypotheses together form a **closed logical system**.

---

## 6. The Paper Story (One-Sentence Version)

> We hypothesize that synthetic-to-field generalization failure in seismic denoising is dominated by two controllable factors — noise distribution mismatch and wavefield representation gap — and we design a method that targets each factor at its source: data generation, input representation, and adaptation strategy.

### The Three-Paragraph Structure

**Paragraph 1 (Problem + Hypothesis):**
Synthetic-trained models fail on field data. Why? We decompose the domain gap into uncontrollable (acquisition geometry) and controllable factors, and hypothesize that noise mismatch ($G_N$) and wavefield representation gap ($G_R$) are the two dominant controllable factors. We provide evidence from controlled experiments.

**Paragraph 2 (Method — Derived from Hypothesis):**
If H1–H3 are correct, the solution has a natural form: (1) generate training data with field-consistent noise statistics, not parametric assumptions; (2) represent the seismic wavefield through multiple attributes (amplitude, dip, FK, phase) rather than amplitude alone; (3) adapt to field data in a noise-aware manner, conditioning on estimated local noise characteristics. Our method implements these three principles.

**Paragraph 3 (Validation):**
We validate on [OpenSeis-RAW / F3 Block / Marmousi+field], showing that (a) each factor independently contributes to generalization, (b) their combination is more effective than standalone domain adaptation, and (c) the method outperforms [LTDD, GSFM, Diffusion Transformer, etc.] on field data while maintaining synthetic performance.

---

## 7. Validation Experiment (Revised per Feedback)

### 7.1 Expanded Design

```
Factor A: Noise Type (3 levels)
  A1: Gaussian noise (baseline — large G_N)
  A2: Mixed synthetic noise (Gaussian + linear events + spikes — medium G_N)
  A3: Field-extracted noise (field-consistent — small G_N)

Factor B: Input Representation (4 levels)  ← EXPANDED
  B1: Amplitude only (baseline — large G_R)
  B2: Amplitude + FK spectrum (tests frequency-wavenumber information)
  B3: Amplitude + Local Dip (tests structural/geometric information)
  B4: Amplitude + FK + Dip (tests complementarity)

Total: 3 × 4 = 12 conditions
Fixed: Restormer backbone across all conditions
```

### 7.2 Why 4 Representation Levels?

The user's critique is correct: if only FK is tested and it fails, we cannot conclude $G_R$ is not real — only that FK is insufficient. With 4 levels:

- **B2 vs B1**: Does frequency information reduce $G_R$?
- **B3 vs B1**: Does structural information reduce $G_R$?
- **B4 vs B2/B3**: Are frequency and structural information **complementary**?

The complementarity result (B4 > B2 + B3 − B1, i.e., super-additivity) would be strong evidence for H2.

### 7.3 Predicted Outcomes (Updated)

| Prediction | Statistical Test | Interpretation if Confirmed |
|-----------|-----------------|---------------------------|
| A3 > A2 > A1 (field PSNR) | Main effect of Factor A, ANOVA | Confirms H1 |
| B4 > B2,B3 > B1 (field PSNR) | Main effect of Factor B, ANOVA | Confirms H2 |
| A3×B4 interaction: B4 benefit largest at A3 | Interaction effect, ANOVA | Confirms H3 — gaps are coupled |
| Domain gap (Field − Synthetic PSNR) minimized at A3+B4 | Planned contrast | Confirms joint reduction is optimal |

### 7.4 Negative Result Interpretations

| If this happens... | ...then this interpretation |
|-------------------|---------------------------|
| Main effect of A is significant, B is not | $G_N$ is real, $G_R$ is not — reframe paper around noise gap only |
| Main effect of B is significant, A is not | $G_R$ is real, but noise type doesn't matter if representation is good |
| No interaction (A×B is null) | $G_N$ and $G_R$ are independent — the "coupled" story is wrong; sequential reduction still works |
| A3+B4 > A3+B2 and A3+B3, but interaction is null | FK and Dip are complementary but not noise-dependent — still supports H2 |

---

## 8. Comparison to Closest Competitors

| Aspect | LTDD (Sang 2026) | GSFM (Cheng 2025) | Zhao et al. (2026) | **This Work** |
|--------|-----------------|-------------------|-------------------|---------------|
| Decomposes domain gap? | ✗ (treats as monolithic) | ✗ | ✗ | ✅ $G_N$ + $G_R$ |
| Noise modeling | ✗ | Implicit (via diffusion) | ✗ (uses TTA) | ✅ Field-consistent, statistical |
| Multi-attribute input | ✗ (amplitude + freq decomp) | ✗ (amplitude only) | ✗ (amplitude only) | ✅ Amplitude + Dip + FK + Phase |
| Seismic-specific attention | ✗ (generic SCSA) | ✗ | ✗ | ✅ Field-prior (Dip + FK) |
| Noise-aware adaptation | ✗ | ✗ (iterative, not noise-cond) | ⚠️ (kurtosis-guided TTA) | ✅ Noise-type-conditioned |
| Controllable vs uncontrollable | ✗ | ✗ | ✗ | ✅ Explicit decomposition |

---

## 9. What Should Be Written Next

1. **Experiment code** for the 3×4 validation experiment (Section 7) — this is the gating item
2. **Method section** for the full paper, following the "Principle → Implementation" structure
3. **Compute budget estimate** for the full experiments

---

## Appendix: Why Not Just "A Better Network"?

A common reviewer question: *"You decomposed the gap into $G_N$ and $G_R$, but your method uses a Transformer with attention. How do we know the improvement comes from your framework and not from the Transformer?"*

**Answer built into the experimental design:**

The validation experiment (Section 7) uses a **fixed Restormer backbone** across all 12 conditions. The factors are noise type and input representation — NOT architecture. This cleanly separates:

- Framework contribution (noise modeling + multi-attribute input) ← tested in validation
- Architecture contribution (Field-prior Guided Attention) ← tested in full method

The full paper then has two experiment sections:
1. **Validation experiment** (Restormer backbone, 12 conditions): proves $G_N$+$G_R$ hypothesis
2. **Full method** (Seismic Prior-guided Transformer): shows that a wavefield-native architecture further improves performance on top of the framework
