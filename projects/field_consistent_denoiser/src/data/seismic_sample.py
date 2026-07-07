"""
Unified seismic data sample specification.

Every sample in the project — whether from synthetic generation, field
surveys, or profiling pipelines — follows this interface.  This is the
single source of truth for data representation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Sample metadata
# ---------------------------------------------------------------------------

@dataclass
class SeismicMeta:
    """Acquisition and processing metadata attached to every sample."""

    # ---- acquisition geometry ---------------------------------------------
    dt: float = 0.004           # temporal sampling interval [s]
    dx: float = 25.0            # receiver interval [m]
    dy: Optional[float] = None  # crossline interval [m] (3D only)
    ds: Optional[float] = None  # source interval [m]
    nt: int = 0                 # number of time samples
    nx: int = 0                 # number of traces (inline)
    ny: Optional[int] = None    # number of crossline traces (3D only)

    # ---- survey metadata --------------------------------------------------
    survey: str = "unknown"     # e.g. "F3", "Marmousi", "OpenSeis-RAW"
    domain: str = "unknown"     # "synthetic" | "field"
    data_type: str = "poststack"  # "poststack" | "prestack" | "gather"

    # ---- coordinate reference ---------------------------------------------
    x0: float = 0.0
    y0: float = 0.0
    inline_azimuth: float = 0.0  # [deg]

    # ---- processing flags -------------------------------------------------
    is_clean: bool = False       # True if this sample is noise-free
    processing_stage: str = ""   # e.g. "raw", "nmo-corrected", "migrated"

    # ---- free-form extension ----------------------------------------------
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "extras"}
        d.update(self.extras)
        return d


# ---------------------------------------------------------------------------
# Core sample container
# ---------------------------------------------------------------------------

@dataclass
class SeismicSample:
    """
    Unified container for a single seismic data sample.

    All data tensors are numpy arrays with shape (nt, nx) for 2D
    or (nt, nx, ny) for 3D.

    ``amplitude`` is always present.  ``noise``, ``clean``, and ``mask``
    are optional and populated depending on the data source and processing
    stage.

    Attributes
    ----------
    amplitude : np.ndarray, shape (nt, nx)
        The primary seismic amplitude data.  May be clean or noisy.
    noise : np.ndarray or None
        Estimated or injected noise component.  ``amplitude - noise``
        should approximate the clean signal.
    clean : np.ndarray or None
        Ground-truth clean signal (available for synthetic data only).
    mask : np.ndarray or None
        Binary mask: 1 = valid data, 0 = missing / dead trace / muted.
    attributes : dict[str, np.ndarray]
        Computed wavefield attributes (dip, FK, coherence, instantaneous
        phase, instantaneous frequency, etc.).  Populated during profiling
        or as pre-computed model inputs.
    meta : SeismicMeta
        Acquisition and processing metadata.
    """
    amplitude: np.ndarray
    meta: SeismicMeta = field(default_factory=SeismicMeta)

    noise: Optional[np.ndarray] = None
    clean: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None

    attributes: Dict[str, np.ndarray] = field(default_factory=dict)

    # ---- validation -------------------------------------------------------
    def __post_init__(self):
        if self.meta.nt == 0:
            self.meta.nt = self.amplitude.shape[0]
        if self.meta.nx == 0:
            self.meta.nx = self.amplitude.shape[1]
        if self.amplitude.ndim == 3 and self.meta.ny is None:
            self.meta.ny = self.amplitude.shape[2]

    # ---- computed properties ----------------------------------------------
    @property
    def shape(self) -> tuple:
        return self.amplitude.shape

    @property
    def is_noisy(self) -> bool:
        return self.noise is not None and np.any(np.abs(self.noise) > 0)

    @property
    def has_clean(self) -> bool:
        return self.clean is not None

    @property
    def estimated_snr_db(self) -> Optional[float]:
        """Estimate SNR when clean reference is available."""
        if self.clean is None:
            return None
        signal_power = np.var(self.clean)
        noise_power = np.var(self.amplitude - self.clean)
        if noise_power < 1e-20:
            return float("inf")
        return float(10 * np.log10(signal_power / noise_power))

    # ---- I/O helpers ------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "amplitude": self.amplitude,
            "noise": self.noise,
            "clean": self.clean,
            "mask": self.mask,
            "attributes": self.attributes,
            "meta": self.meta.to_dict(),
        }

    def copy(self) -> "SeismicSample":
        return copy.deepcopy(self)

    # ---- quick repr -------------------------------------------------------
    def __repr__(self) -> str:
        clean_flag = "C" if self.has_clean else "-"
        noisy_flag = "N" if self.is_noisy else "-"
        attr_keys = list(self.attributes.keys())
        return (
            f"SeismicSample(shape={self.shape}, "
            f"survey={self.meta.survey}, "
            f"clean={clean_flag}, noisy={noisy_flag}, "
            f"attrs={attr_keys})"
        )
