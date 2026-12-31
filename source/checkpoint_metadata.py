"""Metadata-aware checkpoint loading/saving for compacted MoE checkpoints.

Weight tensors (including sliced gate rows, thresholds and expert_bias) live
only in the normal model state dict.  ``config.json`` plus the companion
``compaction_metadata.json`` describe the per-layer surviving expert counts so
a loader can construct every layer with its exact ``E_l`` before loading any
weights.  A 64-expert model is never instantiated for a pruned checkpoint.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from .precision_utils import barrier, distributed_info

METADATA_FILE = "compaction_metadata.json"


def is_baseline_config(config: Any) -> bool:
    """Return True for the unmodified original ``deepseek_baseline`` config.

    The original baseline config has no ``model_format`` / ``routing_type``
    attributes, so detection is based on the config class module first, then
    on optional metadata fields that loaders may attach to the config object.
    """
    if config is None:
        return False
    module = str(getattr(type(config), "__module__", "") or "")
    if "deepseek_baseline" in module:
        return True
    if str(getattr(config, "model_format", "") or "").lower() == "deepseek_baseline":
        return True
    if str(getattr(config, "routing_type", "") or "").lower() == "topk":
        return True
    return False


def is_baseline_model(model: Any) -> bool:
    """Return True when the model (or wrapped model) uses the baseline config."""
    unwrapped = model.module if hasattr(model, "module") else model
    config = getattr(unwrapped, "config", None)
    if is_baseline_config(config):
        return True
    for module in getattr(unwrapped, "modules", lambda: [])():
        if "deepseek_baseline" in str(getattr(type(module), "__module__", "") or ""):
            return True
    return False


def config_is_dynmoe(config: Any) -> bool:
    return not is_baseline_config(config)


def config_moe_layer_indices(config: Any) -> list:
    """MoE decoder-layer indices for both baseline and DYNMoE configs."""
    method = getattr(config, "moe_layer_indices", None)
    if callable(method):
        return list(method())
    if getattr(config, "n_routed_experts", None) is None:
        return []
    n_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    first = int(getattr(config, "first_k_dense_replace", 0) or 0)
    freq = max(1, int(getattr(config, "moe_layer_freq", 1) or 1))
    return [
        idx for idx in range(n_layers)
        if idx >= first and idx % freq == 0
    ]


def config_experts_for_layer(config: Any, layer_idx: int) -> int:
    """Exact per-layer routed-expert count ``E_l`` for either config class."""
    method = getattr(config, "get_experts_for_layer", None)
    if callable(method):
        return int(method(int(layer_idx)))
    return int(getattr(config, "n_routed_experts", 0) or 0)


def read_metadata(model_path: str) -> Dict[str, Any]:
    """Read config.json and optional compaction metadata without building a model."""
    config_path = os.path.join(model_path, "config.json")
    config: Dict[str, Any] = {}
    if os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    meta: Dict[str, Any] = {}
    meta_path = os.path.join(model_path, METADATA_FILE)
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
        except (OSError, ValueError):
            meta = {}

    # Companion metadata wins for routing structure; config remains the
    # fallback for older checkpoints written before compaction_metadata.json.
    merged = dict(config)
    for key in (
        "experts_per_layer",
        "active_expert_ids",
        "old_to_new",
        "n_routed_experts",
        "nominal_n_routed_experts",
        "compaction_count",
        "model_format",
        "model_format_version",
        "routing_type",
    ):
        if key in meta and meta[key] is not None:
            merged[key] = meta[key]
    merged["_metadata_source"] = METADATA_FILE if meta else "config.json"
    return merged


def attach_metadata_to_config(config, model_path: str):
    """Attach pre-read compaction metadata to an already-loaded config object."""
    meta = read_metadata(model_path)
    for key in (
        "experts_per_layer",
        "active_expert_ids",
        "old_to_new",
        "n_routed_experts",
        "nominal_n_routed_experts",
        "compaction_count",
        "model_format",
        "model_format_version",
        "routing_type",
    ):
        if key in meta and meta[key] is not None:
            try:
                setattr(config, key, meta[key])
            except Exception:
                pass
    if getattr(config, "experts_per_layer", None) is None and meta.get("experts_per_layer") is not None:
        config.experts_per_layer = list(meta["experts_per_layer"])
    return config


def model_metadata_json(model) -> Dict[str, Any]:
    unwrapped = model.module if hasattr(model, "module") else model
    cfg = unwrapped.config
    baseline = is_baseline_config(cfg)
    nominal = int(
        getattr(
            cfg,
            "nominal_n_routed_experts",
            getattr(cfg, "n_routed_experts", 64),
        )
    )
    if baseline:
        return {
            "experts_per_layer": None,
            "active_expert_ids": None,
            "old_to_new": None,
            "n_routed_experts": int(getattr(cfg, "n_routed_experts", nominal)),
            "nominal_n_routed_experts": nominal,
            "compaction_count": 0,
            "model_format": "deepseek_baseline",
            "model_format_version": 1,
            "routing_type": "topk",
        }
    return {
        "experts_per_layer": list(getattr(cfg, "experts_per_layer", []) or []),
        "active_expert_ids": getattr(cfg, "active_expert_ids", None),
        "old_to_new": getattr(cfg, "old_to_new", None),
        "n_routed_experts": int(getattr(cfg, "n_routed_experts", 64)),
        "nominal_n_routed_experts": nominal,
        "compaction_count": int(getattr(cfg, "compaction_count", 0) or 0),
        "model_format": str(getattr(cfg, "model_format", "deepseek_dynmoe")),
        "model_format_version": int(getattr(cfg, "model_format_version", 1) or 1),
        "routing_type": str(getattr(cfg, "routing_type", "dynmoe")),
    }


def save_model_and_tokenizer_rank0(model, tokenizer, output_dir: str, metadata: Optional[Dict[str, Any]] = None):
    """Save model weights/config + companion metadata on rank 0, then barrier.

    Must be called at a clean stage boundary (after training and optional
    compaction), never while a DeepSpeed engine is still being stepped.
    """
    inited, rank, _, _ = distributed_info()
    os.makedirs(output_dir, exist_ok=True)
    saved_path = None
    if not inited or rank == 0:
        unwrapped = model.module if hasattr(model, "module") else model
        meta = dict(metadata or model_metadata_json(unwrapped))
        # Write metadata separately before weights so interruption leaves a
        # readable description of the checkpoint on disk.
        with open(os.path.join(output_dir, METADATA_FILE), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        # save_pretrained writes config.json + model.safetensors/bin only.
        unwrapped.save_pretrained(output_dir, safe_serialization=True)
        if tokenizer is not None:
            tokenizer.save_pretrained(output_dir)
        saved_path = output_dir
        print(f"Saved compacted checkpoint and metadata to: {output_dir}")
    barrier()
    return saved_path


__all__ = [
    "METADATA_FILE",
    "read_metadata",
    "attach_metadata_to_config",
    "model_metadata_json",
    "save_model_and_tokenizer_rank0",
]
