"""Shared utilities for clean stage boundaries.

Hard pruning is applied only after ``trainer.train()`` returns.  The helpers
here are used by both pretraining and fine-tuning so a compacted checkpoint is
recalibrated, reported, and accompanied by metadata in the same way in every
stage.  The caller/launcher is responsible for starting the next stage in a
fresh process; :func:`memory_utils.relaunch_process` provides the optional
exec-based hand-off when a next-stage command is configured.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import torch

from .model import calibrate_model_thresholds
from ..precision_utils import is_rank_zero


def calibration_batches(
    dataset,
    collator,
    batch_size: int,
    num_batches: int,
    device,
) -> List[Dict[str, torch.Tensor]]:
    """Collect a small deterministic set of calibration batches on ``device``."""
    if dataset is None or collator is None:
        return []
    from torch.utils.data import DataLoader

    batches: List[Dict[str, torch.Tensor]] = []
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(batch_size)),
        collate_fn=collator,
        shuffle=False,
    )
    for index, batch in enumerate(loader):
        if index >= max(1, int(num_batches)):
            break
        batches.append(
            {
                key: value.to(device)
                for key, value in batch.items()
                if isinstance(value, torch.Tensor)
                and key in ("input_ids", "attention_mask")
            }
        )
    return batches


def measured_k_per_layer(calibration: Optional[Dict[str, Any]], n_moe_layers: int):
    """Return post-pruning calibrated mean k per layer when available."""
    if not calibration or not calibration.get("calibrated"):
        return None
    layers = sorted(
        calibration.get("layers", []), key=lambda item: item.get("layer_idx", 0)
    )
    measured = [
        float(item["measured_k"])
        for item in layers
        if item.get("calibrated") and item.get("measured_k") is not None
    ]
    if len(measured) == int(n_moe_layers) and int(n_moe_layers) > 0:
        return measured
    return None


def apply_stage_boundary_compaction(
    model,
    adaptive_callback,
    moemetrics_callback,
    train_dataset,
    data_collator,
    per_device_batch: int,
    output_dir: str,
) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Apply a pending plan, recalibrate thresholds, and report the boundary.

    Must be called on every rank after ``trainer.train()`` has completed.  The
    function does not save the checkpoint; callers save the (now compacted)
    unwrapped model on rank 0 with a barrier and then clean up/relaunch.
    """
    if adaptive_callback is None or not getattr(adaptive_callback, "pending_plan", None):
        return None, None

    unwrapped = model.module if hasattr(model, "module") else model
    compaction_report = adaptive_callback.apply_pending_plan(unwrapped)
    if compaction_report is None:
        return None, None

    final_dir = os.path.join(output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    device = next(unwrapped.parameters()).device
    calib: Optional[Dict[str, Any]] = None
    try:
        batches = calibration_batches(
            train_dataset,
            data_collator,
            batch_size=max(1, int(per_device_batch)),
            num_batches=max(1, int(getattr(unwrapped.config, "calibration_batches", 16))),
            device=device,
        )
        if batches:
            calib = calibrate_model_thresholds(
                unwrapped,
                batches,
                target_k=float(getattr(unwrapped.config, "threshold_target_k", 3.0)),
                device=device,
                max_batches=len(batches),
            )
        else:
            calib = {"calibrated": False, "error": "no calibration batches available"}
    except Exception as exc:  # pragma: no cover - defensive runtime path
        calib = {"calibrated": False, "error": str(exc)}
    compaction_report["threshold_recalibration"] = calib
    adaptive_callback.mark_compacted(compaction_report, model=unwrapped)
    if moemetrics_callback is not None and hasattr(
        moemetrics_callback, "refresh_after_compaction"
    ):
        moemetrics_callback.refresh_after_compaction(unwrapped)

    if is_rank_zero():
        try:
            with open(
                os.path.join(final_dir, "compaction_report.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(compaction_report, handle, indent=2)
        except OSError:
            pass

    print("\n" + "=" * 60)
    print("HARD-PRUNING STAGE BOUNDARY COMPACTION")
    print("=" * 60)
    print(f" Per-layer E_l : {compaction_report.get('experts_per_layer')}")
    print(f" Compaction #  : {compaction_report.get('compaction_count')}")
    print(" Compacted checkpoint saved on rank 0. Start the next stage in a")
    print(" fresh process with a fresh DeepSpeed engine/optimizer/scheduler.")
    print("=" * 60)
    return compaction_report, calib


__all__ = [
    "apply_stage_boundary_compaction",
    "calibration_batches",
    "measured_k_per_layer",
]
