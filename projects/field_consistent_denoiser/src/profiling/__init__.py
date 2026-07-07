"""
Domain Gap Profiling module.

Usage::

    from src.profiling import compare_domains, GapReport, GapTracker

    report = compare_domains(synthetic_dataset, field_dataset)
    report.print_summary()

    # Track GI decay across configurations
    tracker = GapTracker(field_dataset)
    gi0 = tracker.measure("Baseline", syn_baseline)
    gi1 = tracker.measure("+Field Noise", syn_noise_improved)
    tracker.plot_curve("gi_decay.pdf")
"""

from .gap_models import GapReport, DimensionGap
from .compare_domains import compare_domains, GapTracker
from .report_generator import generate_report
