"""
Data layer: unified data specification, transforms, and dataset loaders.

Usage::

    from src.data import SeismicSample, SeismicMeta
    from src.data import SyntheticDataset, PatchDataset
    from src.data.transforms import (
        ComputeAllAttributes, AddGaussianNoise,
        AddMixedNoise, AddFieldExtractedNoise,
    )
"""

from .seismic_sample import SeismicSample, SeismicMeta
from .dataset import SeismicDataset, SyntheticDataset, PatchDataset

# SegyDataset requires segyio (optional)
try:
    from .dataset import SegyDataset
except ImportError:
    pass
