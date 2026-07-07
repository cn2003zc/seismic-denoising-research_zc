"""Model implementations.

Phase 3: Restormer baseline with configurable input channels.
Phase 4: Three candidate wavefield-prior injection mechanisms.
"""

from .restormer import Restormer, create_restormer
from .field_prior_attention import (
    CandidateA_AttentionBias,
    CandidateB_AttentionMask,
    CandidateC_FeatureModulation,
    PriorInjectionBlock,
    build_candidate_model,
    CANDIDATES,
)
from .field_noise_modeler import (
    GroundRollProfiler,
    GroundRollGenerator,
    create_gr_generator_from_bank,
)
from .noise_aware_adapter import (
    NoiseAwareAdapter,
    NoiseTypeEstimator,
    FieldAdapter,
)
from .field_consistent_denoiser import create_field_denoiser
