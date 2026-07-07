"""
Wavefield-Prior Injection Mechanisms — Three Candidates (P4 Method Exploration).

Phase 3 proved: Early Fusion (FK/Dip concatenated as input channels) fails.
Phase 3 did NOT prove: which injection mechanism works.

These three candidates represent plausible alternatives.  Each is a minimal
module (~50-150 lines) designed to be inserted into a Restormer TransformerBlock
at the encoder level.  P4 screening (20-40 epochs) will compare them.

ALL THREE are candidates.  None is assumed correct.

IMPORTANT (B1 fix): FK and Dip priors are computed ONCE from the raw seismic
input data (not from deep encoder features).  They are then downsampled to
match each encoder level's spatial resolution and passed to PriorInjectionBlock.
This ensures the FK spectrum and dip field carry physical meaning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ===================================================================
# Shared: compute FK magnitude and Dip field from RAW SEISMIC INPUT
# ===================================================================
# These are called ONCE per forward pass on the (B, 1, H, W) input data,
# NOT on intermediate encoder features.  The resulting priors are
# downsampled and passed to each PriorInjectionBlock.

def compute_fk_prior(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Log-magnitude FK spectrum from RAW seismic input, normalized to [0, 1].

    Args:
        x: (B, 1, H, W) raw seismic amplitude (NOT encoder features)
    Returns:
        (B, 1, H, W) normalized log-magnitude FK spectrum
    """
    B, C, H, W = x.shape
    # Use the single amplitude channel directly
    fk = torch.fft.fft2(x[:, 0:1, :, :].to(torch.float32))
    fk_s = torch.fft.fftshift(fk)
    mag = torch.abs(fk_s)
    mag = torch.log1p(mag)
    # Stable normalization: clamp range to avoid division by near-zero
    mag_min = mag.amin(dim=(2, 3), keepdim=True)
    mag_max = mag.amax(dim=(2, 3), keepdim=True)
    denom = (mag_max - mag_min).clamp_min(eps)
    return ((mag - mag_min) / denom).to(x.dtype)


def compute_dip_prior(x: torch.Tensor, sigma: float = 3.0) -> torch.Tensor:
    """
    Structure-tensor dip from RAW seismic input, normalized to [-1, 1].

    Args:
        x: (B, 1, H, W) raw seismic amplitude (NOT encoder features)
    Returns:
        (B, 1, H, W) normalized dip field
    """
    B, C, H, W = x.shape
    x_m = x[:, 0:1, :, :].to(torch.float32)  # use amplitude channel

    # Sobel kernels — created once per device
    device = x.device
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                       device=device, dtype=torch.float32).view(1, 1, 3, 3)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
                       device=device, dtype=torch.float32).view(1, 1, 3, 3)

    # Vectorized over batch — no for-loop
    # Use groups=1 with the single-channel input
    gx = F.conv2d(x_m, kx, padding=1)  # (B, 1, H, W)
    gy = F.conv2d(x_m, ky, padding=1)  # (B, 1, H, W)

    # Gaussian blur — create kernel once, apply grouped
    ks = int(4 * sigma + 1) | 1
    ax = torch.arange(ks, device=device, dtype=torch.float32) - ks // 2
    g = torch.exp(-0.5 * (ax / sigma) ** 2)
    g = g / g.sum()
    g2d = (g[:, None] @ g[None, :]).view(1, 1, ks, ks)

    def _blur(t):
        return F.conv2d(t, g2d, padding=ks // 2)

    Gxx = _blur(gx * gx)
    Gyy = _blur(gy * gy)
    Gxy = _blur(gx * gy)
    dip = 0.5 * torch.atan2(2 * Gxy, Gxx - Gyy + 1e-10)
    return torch.tanh(dip).to(x.dtype)


# ===================================================================
# Candidate A: Attention Bias (Dip → additive bias before softmax)
# ===================================================================

class CandidateA_AttentionBias(nn.Module):
    """
    Dip → per-channel additive bias added to features BEFORE self-attention.

    Hypothesis: structural direction (dip) can softly guide which tokens
    the attention mechanism attends to, without forcing hard suppression.

    The dip prior is pre-computed from the raw seismic input and passed in
    via forward(); it is NOT computed from encoder features.
    """

    def __init__(self, channels: int, bias_init_scale: float = 0.05):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(bias_init_scale))
        self.dip_to_bias = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor, dip_prior: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) encoder features
            dip_prior: (B, 1, H, W) pre-computed dip field from raw input
        Returns:
            (B, C, H, W) biased features: x + bias
        """
        bias = self.dip_to_bias(dip_prior) * self.scale  # (B, C, H, W)
        return x + bias


# ===================================================================
# Candidate B: Attention Mask (FK energy → multiplicative gate on V)
# ===================================================================

class CandidateB_AttentionMask(nn.Module):
    """
    FK energy → per-channel multiplicative gate on VALUE tensor.

    Hypothesis: ground-roll energy in FK space can identify spatial regions
    that should be suppressed during feature aggregation.

    The FK prior is pre-computed from the raw seismic input and passed in
    via forward(); it is NOT computed from encoder features.
    """

    def __init__(self, channels: int, gate_temperature: float = 0.5):
        super().__init__()
        self.temperature = gate_temperature
        self.fk_to_gate = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, fk_prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C, H, W) encoder features
            fk_prior: (B, 1, H, W) pre-computed FK magnitude from raw input
        Returns:
            gated: (B, C, H, W) x * mask
            mask:  (B, C, H, W) the computed gate [0, 1]
        """
        mask = self.fk_to_gate(fk_prior)       # (B, C, H, W)
        mask = mask ** self.temperature         # sharpen
        return x * mask, mask


# ===================================================================
# Candidate C: Feature Modulation (FK+Dip → FiLM-style scale+shift)
# ===================================================================

class CandidateC_FeatureModulation(nn.Module):
    """
    FK + Dip → per-channel scale (γ) and shift (β) via FiLM.

    Hypothesis: a unified modulation that conditions on BOTH FK energy
    (frequency-domain) and dip (structure-domain) may be more stable than
    operating on either prior alone.

    Both priors are pre-computed from the raw seismic input and passed in
    via forward(); they are NOT computed from encoder features.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.prior_proj = nn.Sequential(
            nn.Conv2d(2, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, fk_prior: torch.Tensor,
                dip_prior: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) encoder features
            fk_prior: (B, 1, H, W) pre-computed FK magnitude from raw input
            dip_prior: (B, 1, H, W) pre-computed dip field from raw input
        Returns:
            (B, C, H, W) modulated features
        """
        prior = torch.cat([fk_prior, dip_prior], dim=1)  # (B, 2, H, W)
        gamma_beta = self.prior_proj(prior)               # (B, 2C, H, W)
        gamma, beta = gamma_beta.chunk(2, dim=1)          # each (B, C, H, W)

        gamma = torch.tanh(gamma) * 0.1                    # small modulation
        beta = torch.tanh(beta) * 0.1

        # FiLM should be residual around identity. Using gamma * x + beta with
        # small tanh gamma would shrink features toward zero at initialization
        # and unfairly weaken Candidate C.
        return (1.0 + gamma) * x + beta


# ===================================================================
# Unified Restormer Block adapter — inject ANY candidate
# ===================================================================

class PriorInjectionBlock(nn.Module):
    """
    Restormer TransformerBlock with an injected PriorInjection module.

    The prior module receives pre-computed FK/Dip priors (computed once from
    the raw seismic input) alongside encoder features.  This ensures the
    physical priors carry meaningful frequency-wavenumber and structural
    information, rather than being computed from abstract deep features.
    """

    def __init__(self, channels: int, num_heads: int, prior_module: nn.Module):
        super().__init__()
        from .restormer import MDTA, GDFN
        self.norm1 = nn.LayerNorm(channels)
        self.attn = MDTA(channels, num_heads)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = GDFN(channels)
        self.prior = prior_module
        # Detect which candidate this is to know what args to pass
        self._is_candidate_a = isinstance(prior_module, CandidateA_AttentionBias)
        self._is_candidate_b = isinstance(prior_module, CandidateB_AttentionMask)
        self._is_candidate_c = isinstance(prior_module, CandidateC_FeatureModulation)

    def _attn_block(self, x, fk_prior=None, dip_prior=None):
        # Apply prior with pre-computed FK/Dip
        if self._is_candidate_a:
            x_mod = self.prior(x, dip_prior)
        elif self._is_candidate_b:
            x_mod = self.prior(x, fk_prior)
        elif self._is_candidate_c:
            x_mod = self.prior(x, fk_prior, dip_prior)
        else:
            x_mod = self.prior(x)

        # Handle tuple return (CandidateB returns (gated, mask))
        if isinstance(x_mod, tuple):
            x_mod = x_mod[0]
        return self.attn(
            self.norm1(x_mod.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        )

    def _ffn_block(self, x):
        return self.ffn(
            self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        )

    def forward(self, x, fk_prior=None, dip_prior=None):
        if self.training and x.requires_grad:
            from torch.utils.checkpoint import checkpoint

            def _attn_with_priors(feat, fk, dip):
                return self._attn_block(feat, fk, dip)

            x = x + checkpoint(_attn_with_priors, x, fk_prior, dip_prior,
                               use_reentrant=False)
            x = x + checkpoint(self._ffn_block, x, use_reentrant=False)
        else:
            x = x + self._attn_block(x, fk_prior, dip_prior)
            x = x + self._ffn_block(x)
        return x


# ===================================================================
# PriorGuidedRestormer — pre-computes FK/Dip from input, injects into encoder
# ===================================================================

class PriorGuidedRestormer(nn.Module):
    """
    Restormer wrapper that pre-computes FK and Dip priors from the RAW
    seismic input once per forward pass, then downsamples them to match
    each encoder level's spatial resolution.

    This fixes the B1 issue: FK/Dip are now computed on actual seismic
    data (with physical meaning), not on deep encoder features.
    """

    def __init__(self, base_restormer: nn.Module):
        super().__init__()
        self.in_channels = getattr(base_restormer, 'in_channels', 1)
        self.out_channels = getattr(base_restormer, 'out_channels', 1)

        # Copy submodules from base Restormer
        self.input_proj = base_restormer.input_proj
        self.encoder_level1 = base_restormer.encoder_level1
        self.down1 = base_restormer.down1
        self.encoder_level2 = base_restormer.encoder_level2
        self.down2 = base_restormer.down2
        self.encoder_level3 = base_restormer.encoder_level3
        self.down3 = base_restormer.down3
        self.bottleneck = base_restormer.bottleneck
        self.refinement = base_restormer.refinement
        self.up1 = base_restormer.up1
        self.decoder_level3 = base_restormer.decoder_level3
        self.up2 = base_restormer.up2
        self.decoder_level2 = base_restormer.decoder_level2
        self.up3 = base_restormer.up3
        self.decoder_level1 = base_restormer.decoder_level1
        self.output_proj = base_restormer.output_proj

    def _forward_encoder_level(self, level, x, fk, dip):
        """Forward through an encoder level that may contain PriorInjectionBlocks."""
        if isinstance(level, nn.Sequential):
            for block in level:
                if isinstance(block, PriorInjectionBlock):
                    x = block(x, fk_prior=fk, dip_prior=dip)
                else:
                    x = block(x)
        else:
            x = level(x)
        return x

    def forward(self, x):
        # ---- Compute FK and Dip priors ONCE from raw input ----
        fk_full = compute_fk_prior(x)      # (B, 1, H, W)
        dip_full = compute_dip_prior(x)     # (B, 1, H, W)

        # ---- Input projection ----
        x = self.input_proj(x)

        # ---- Encoder with prior injection ----
        # Level 1: full resolution priors
        enc1 = self._forward_encoder_level(self.encoder_level1, x, fk_full, dip_full)
        x = self.down1(enc1)

        # Level 2: 2× downsampled priors
        fk_d2 = F.avg_pool2d(fk_full, 2)
        dip_d2 = F.avg_pool2d(dip_full, 2)
        enc2 = self._forward_encoder_level(self.encoder_level2, x, fk_d2, dip_d2)
        x = self.down2(enc2)

        # Level 3: 4× downsampled priors
        fk_d4 = F.avg_pool2d(fk_full, 4)
        dip_d4 = F.avg_pool2d(dip_full, 4)
        enc3 = self._forward_encoder_level(self.encoder_level3, x, fk_d4, dip_d4)
        x = self.down3(enc3)

        # ---- Bottleneck + Refinement (no prior injection) ----
        x = self.bottleneck(x)
        x = self.refinement(x)

        # ---- Decoder with skip connections ----
        x = self.up1(x) + enc3
        x = self.decoder_level3(x)

        x = self.up2(x) + enc2
        x = self.decoder_level2(x)

        x = self.up3(x) + enc1
        x = self.decoder_level1(x)

        return self.output_proj(x)


# ===================================================================
# Factory: build Restormer with a specific candidate
# ===================================================================

CANDIDATES = {
    "A": CandidateA_AttentionBias,
    "B": CandidateB_AttentionMask,
    "C": CandidateC_FeatureModulation,
}


def build_candidate_model(candidate: str, dim: int = 48) -> nn.Module:
    """
    Build a PriorGuidedRestormer with the specified candidate prior injection.

    FK and Dip priors are pre-computed from the raw seismic input once per
    forward pass, then downsampled and injected at each encoder level.

    Parameters
    ----------
    candidate : "A", "B", or "C"
    dim : base feature dimension

    Returns
    -------
    PriorGuidedRestormer with PriorInjectionBlock at encoder levels.
    """
    from .restormer import Restormer

    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate '{candidate}'. Choose A, B, or C.")

    # Build standard Restormer first
    base = Restormer(in_channels=1, out_channels=1, dim=dim)
    PriorCls = CANDIDATES[candidate]

    # Replace encoder-level blocks with prior-injected versions
    num_blocks = (4, 6, 6, 8)
    num_heads = (1, 2, 4, 8)

    def _replace_level(level_name: str, ch: int, nh: int, n_blocks: int):
        blocks = nn.Sequential(*[
            PriorInjectionBlock(ch, nh, PriorCls(ch))
            for _ in range(n_blocks)
        ])
        setattr(base, level_name, blocks)

    _replace_level("encoder_level1", dim, num_heads[0], num_blocks[0])
    _replace_level("encoder_level2", dim * 2, num_heads[1], num_blocks[1])
    _replace_level("encoder_level3", dim * 4, num_heads[2], num_blocks[2])

    # Wrap in PriorGuidedRestormer to pre-compute priors from input
    return PriorGuidedRestormer(base)
