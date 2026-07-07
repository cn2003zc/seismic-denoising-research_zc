"""
Data models for Gap Profiling — no dependencies on analyzers.

Separated from compare_domains.py to avoid circular imports.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class DimensionGap:
    """Gap metrics for a single profiling dimension."""
    name: str
    metric: float
    p_value: Optional[float] = None
    details: dict = field(default_factory=dict)
    figure_path: Optional[str] = None

    def is_significant(self, alpha: float = 0.01) -> bool:
        if self.p_value is None:
            return True
        return self.p_value < alpha

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "metric": round(self.metric, 4),
            "p_value": round(self.p_value, 6) if self.p_value else None,
            "significant": self.is_significant(),
            "details": self.details,
        }


@dataclass
class GapReport:
    """Complete domain gap profiling report."""
    synthetic_name: str
    field_name: str
    dimensions: List[DimensionGap]
    gap_index: float
    gap_index_breakdown: dict = field(default_factory=dict)
    summary_text: str = ""
    output_dir: str = ""

    def to_dict(self) -> dict:
        return {
            "synthetic": self.synthetic_name,
            "field": self.field_name,
            "gap_index": round(self.gap_index, 4),
            "breakdown": self.gap_index_breakdown,
            "dimensions": [d.to_dict() for d in self.dimensions],
            "summary": self.summary_text,
        }

    def save(self, path: str) -> None:
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                import numpy as np
                if isinstance(obj, (np.floating,)):
                    return float(obj)
                if isinstance(obj, (np.integer,)):
                    return int(obj)
                if isinstance(obj, (np.ndarray,)):
                    return obj.tolist()
                return super().default(obj)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, cls=NumpyEncoder)

    def print_summary(self) -> None:
        print(f"\n{'='*60}")
        print(f"  Domain Gap Report: {self.synthetic_name} → {self.field_name}")
        print(f"{'='*60}")
        print(f"  Gap Index (GI): {self.gap_index:.3f}")
        print(f"{'='*60}")
        for d in self.dimensions:
            sig = "SIG" if d.is_significant() else "ns "
            p_str = f'{d.p_value:.2e}' if d.p_value is not None else 'N/A'
            print(f"  {d.name:25s}  {d.metric:.3f}  p={p_str:>8}  [{sig}]")
        print(f"{'='*60}\n")
        if self.summary_text:
            print(self.summary_text)
