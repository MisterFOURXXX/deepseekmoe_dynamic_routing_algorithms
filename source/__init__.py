"""Revised DeepSeekMoE package exports and process-wide runtime defaults."""
from __future__ import annotations

import os

# Set before any CUDA initialisation in the process (spec §2.3 / bug-fix 10).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Install DynamicCache compatibility shims for the original baseline model
# before any model module is imported/constructed.
from . import cache_compat  # noqa: F401

from .memory_utils import (
    clear_cached_data,
    clear_gpu_memory,
    cleanup_trainer,
    process_tree_pss_gb,
)

__all__ = [
    "assumption_analysis",
    "baseline_compat",
    "cache_compat",
    "checkpoint_metadata",
    "data_preprocessing",
    "deepseek_baseline",
    "deepseek_dynamics_routing",
    "evaluation",
    "fine_tuning_utils",
    "memory_utils",
    "precision_utils",
    "training_utils",
    "clear_cached_data",
    "clear_gpu_memory",
    "cleanup_trainer",
    "process_tree_pss_gb",
]
