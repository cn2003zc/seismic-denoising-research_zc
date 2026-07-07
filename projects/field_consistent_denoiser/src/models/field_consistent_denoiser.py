"""
Field-Consistent Denoiser wrapper (P4 candidate integration).

Thin integration layer: wraps a Restormer with PriorGuidedRestormer
for FK/Dip prior injection.  The actual candidate logic lives in
field_prior_attention.py.

Prior computation happens ONCE on the raw seismic input (not on
intermediate features), ensuring physical meaning of FK and Dip.
"""

import torch.nn as nn
from .field_prior_attention import PriorGuidedRestormer, CANDIDATES


def create_field_denoiser(dim: int = 48, candidate: str | None = None) -> nn.Module:
    """
    Build a denoiser with optional prior injection.

    Args:
        dim: base feature dimension
        candidate: "A", "B", "C" for prior injection, or None for baseline Restormer

    Returns:
        PriorGuidedRestormer (if candidate is set) or standard Restormer (baseline)
    """
    from .restormer import Restormer

    if candidate is None:
        return Restormer(in_channels=1, out_channels=1, dim=dim)

    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate '{candidate}'. Choose A, B, C, or None.")

    from .field_prior_attention import build_candidate_model
    return build_candidate_model(candidate, dim=dim)
