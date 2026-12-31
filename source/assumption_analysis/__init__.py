"""Baseline over-activation / imbalance / redundancy assumption analysis.

This package is standalone from training/evaluation: it reads a frozen trained
``deepseek_baseline`` checkpoint and performs inference-only counterfactual
analysis on held-out datasets:

* Excess Assignment Ratio from Top-r (r=1..6) truncation;
* Active MaxVio (unified per-layer metric);
* Marginal Loss Utility (leave-one-expert-muted ΔNLL) for the most-used experts.

The unmodified original ``source/deepseek_baseline`` is never edited; all gate
masking and expert muting is applied temporarily at evaluation time via
context managers in :mod:`.gate_controls`.
"""
from .data import (
    prepare_analysis_datasets,
    prepare_minipile_analysis,
    prepare_slimpajama_analysis,
    print_analysis_dataset_summary,
    summarize_analysis_dataset,
)
from .runner import (
    print_baseline_assumption_summary,
    run_baseline_assumption_analysis,
    run_baseline_assumption_suite,
)

__all__ = [
    "prepare_analysis_datasets",
    "prepare_minipile_analysis",
    "prepare_slimpajama_analysis",
    "print_analysis_dataset_summary",
    "summarize_analysis_dataset",
    "print_baseline_assumption_summary",
    "run_baseline_assumption_analysis",
    "run_baseline_assumption_suite",
]
