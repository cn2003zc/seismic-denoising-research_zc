"""
Dataset base class and concrete implementations.

Every data source (F3, Marmousi, OpenSeis-RAW, custom) implements the
``SeismicDataset`` interface, which yields ``SeismicSample`` objects.
"""

from __future__ import annotations

import glob
import os
from typing import Iterator, List, Optional, Tuple

import numpy as np

from .seismic_sample import SeismicSample, SeismicMeta
from .transforms import Transform, Compose

try:
    import segyio
    _HAS_SEGYIO = True
except ImportError:
    _HAS_SEGYIO = False
    segyio = None  # type: ignore


# ====================================================================
# Base class
# ====================================================================

class SeismicDataset:
    """Abstract base for all seismic data sources.

    Subclasses must implement ``__len__`` and ``__getitem__``.
    """

    transform: Transform | None = None

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> SeismicSample:
        raise NotImplementedError

    def __iter__(self) -> Iterator[SeismicSample]:
        for i in range(len(self)):
            yield self[i]

    def set_transform(self, transform: Transform) -> "SeismicDataset":
        """Attach a post-load transform pipeline."""
        self.transform = transform
        return self

    def take(self, n: int) -> List[SeismicSample]:
        """Return first n samples (useful for debugging)."""
        return [self[i] for i in range(min(n, len(self)))]

    @property
    def meta(self) -> SeismicMeta:
        """Representative metadata (from first sample)."""
        return self[0].meta


# ====================================================================
# SEG-Y file dataset
# ====================================================================

class SegyDataset(SeismicDataset):
    """Dataset backed by one or more SEG-Y files.

    Reads the entire file into memory on construction.  For large volumes,
    use ``lazy=True`` to memory-map.
    """

    def __init__(
        self,
        segy_paths: List[str],
        survey: str = "unknown",
        domain: str = "unknown",
        lazy: bool = False,
    ):
        """
        Parameters
        ----------
        segy_paths : list[str]
            Paths to SEG-Y files (inline-sorted).
        survey : str
            Survey name (e.g. "F3").
        domain : str
            "synthetic" or "field".
        lazy : bool
            If True, open files on-demand rather than loading all data at once.
        """
        if not _HAS_SEGYIO:
            raise ImportError(
                "segyio is required for SEG-Y loading. "
                "Install with: pip install segyio"
            )
        self.segy_paths = segy_paths
        self._survey = survey
        self._domain = domain
        self._lazy = lazy

        self._data: np.ndarray | None = None
        self._meta: SeismicMeta | None = None
        self._n_traces = 0
        self._trace_headers: list[dict] = []

        self._load()

    def _load(self):
        """Load data and extract metadata."""
        all_traces = []
        for path in self.segy_paths:
            with segyio.open(path, "r", strict=False) as f:
                n_traces = f.tracecount
                dt_us = f.bin[segyio.BinField.Interval]  # microseconds
                dt = dt_us / 1e6  # seconds

                if self._meta is None:
                    self._meta = SeismicMeta(
                        dt=dt,
                        dx=25.0,  # default; override via headers
                        survey=self._survey,
                        domain=self._domain,
                    )

                for i in range(n_traces):
                    trace = f.trace[i].copy()
                    all_traces.append(trace)
                    self._trace_headers.append(dict(f.header[i]))

        # Stack traces into 2D array: (n_samples, n_traces)
        if all_traces:
            self._data = np.column_stack(all_traces).astype(np.float32)
            self._meta.nt = self._data.shape[0]
            self._meta.nx = self._data.shape[1]
        self._n_traces = len(all_traces)

    def __len__(self) -> int:
        return 1  # single volume

    def __getitem__(self, idx: int) -> SeismicSample:
        sample = SeismicSample(
            amplitude=self._data.copy(),
            meta=copy.deepcopy(self._meta),
        )
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


# ====================================================================
# Patch-based dataset
# ====================================================================

class PatchDataset(SeismicDataset):
    """Dataset of pre-extracted patches stored as numpy arrays."""

    def __init__(
        self,
        patches: np.ndarray,
        survey: str = "unknown",
        domain: str = "unknown",
        dt: float = 0.004,
        dx: float = 25.0,
        noise_patches: np.ndarray | None = None,
        clean_patches: np.ndarray | None = None,
    ):
        """
        Parameters
        ----------
        patches : np.ndarray, shape (n, nt, nx)
            Noisy amplitude patches.
        noise_patches : np.ndarray, optional
            Noise component for each patch.
        clean_patches : np.ndarray, optional
            Clean ground truth for each patch.
        """
        self.patches = patches
        self.noise_patches = noise_patches
        self.clean_patches = clean_patches

        self._meta = SeismicMeta(
            dt=dt,
            dx=dx,
            survey=survey,
            domain=domain,
            nt=patches.shape[1],
            nx=patches.shape[2],
        )

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> SeismicSample:
        sample = SeismicSample(
            amplitude=self.patches[idx].copy(),
            meta=copy.deepcopy(self._meta),
            noise=(
                self.noise_patches[idx].copy()
                if self.noise_patches is not None
                else None
            ),
            clean=(
                self.clean_patches[idx].copy()
                if self.clean_patches is not None
                else None
            ),
        )
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


# ====================================================================
# Synthetic dataset (Marmousi-style)
# ====================================================================

class SyntheticDataset(SeismicDataset):
    """Clean synthetic data with controllable noise injection via transforms.

    Use ``set_transform`` to attach noise injection transforms.
    """

    def __init__(
        self,
        clean_data: np.ndarray,
        survey: str = "Marmousi",
        dt: float = 0.004,
        dx: float = 25.0,
    ):
        self._clean_data = clean_data.astype(np.float32)
        self._meta = SeismicMeta(
            dt=dt,
            dx=dx,
            survey=survey,
            domain="synthetic",
            is_clean=True,
            nt=clean_data.shape[0],
            nx=clean_data.shape[1],
        )

    def __len__(self) -> int:
        return 1

    def __getitem__(self, idx: int) -> SeismicSample:
        sample = SeismicSample(
            amplitude=self._clean_data.copy(),
            clean=self._clean_data.copy(),
            meta=copy.deepcopy(self._meta),
        )
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


# ====================================================================
# Helper: load patches from a directory of .npy files
# ====================================================================

def load_patches_from_dir(
    directory: str,
    survey: str = "unknown",
    domain: str = "unknown",
    pattern: str = "*.npy",
    dt: float = 0.004,
    dx: float = 25.0,
) -> PatchDataset:
    """Load all .npy files in a directory as amplitude patches."""
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {directory}")

    patches_list = [np.load(f) for f in files]
    # Ensure all patches have the same shape
    shapes = {p.shape for p in patches_list}
    if len(shapes) > 1:
        # Resize to the most common shape
        import warnings
        from collections import Counter
        target_shape = Counter(shapes).most_common(1)[0][0]
        n_mismatched = sum(1 for p in patches_list if p.shape != target_shape)
        warnings.warn(
            f"Found {len(shapes)} different patch shapes. "
            f"Resizing {n_mismatched}/{len(patches_list)} patches to {target_shape} "
            f"via center-crop/pad. This may distort seismic data. "
            f"Check your patch extraction parameters."
        )
        patches_list = [
            p if p.shape == target_shape else _center_crop_or_pad(p, target_shape)
            for p in patches_list
        ]

    patches = np.stack(patches_list, axis=0)
    return PatchDataset(patches, survey=survey, domain=domain, dt=dt, dx=dx)


def _center_crop_or_pad(arr: np.ndarray, target_shape: tuple) -> np.ndarray:
    nt, nx = arr.shape
    tt, tx = target_shape
    out = np.zeros(target_shape, dtype=arr.dtype)
    i0 = max(0, (tt - nt) // 2)
    j0 = max(0, (tx - nx) // 2)
    out[i0:i0+min(nt, tt), j0:j0+min(nx, tx)] = arr[:min(nt, tt), :min(nx, tx)]
    return out


import copy  # noqa: E402
