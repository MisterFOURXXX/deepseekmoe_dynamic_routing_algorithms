"""Metadata-aware model loading for evaluation.

The checkpoint metadata (``compaction_metadata.json`` / ``config.json``) is
read *before* any model object is constructed, so every MoE layer is created
with its exact surviving ``E_l``.  A compacted checkpoint is never instantiated
as a nominal 64-expert model and patched afterwards.

The original ``deepseek_baseline`` package is loaded through the external
compatibility wrapper (:mod:`baseline_compat`) so chunked training loss and
gradient-checkpointing support work without editing the baseline files.
"""
from __future__ import annotations

import torch
from transformers import AutoTokenizer
from transformers.generation.utils import GenerationMixin

from .. import cache_compat  # noqa: F401  (installs DynamicCache shims)
from ..baseline_compat import DeepseekForCausalLM as BaselineModel
from ..checkpoint_metadata import (
    attach_metadata_to_config,
    config_experts_for_layer,
    config_moe_layer_indices,
    read_metadata,
)
from ..data_preprocessing.preprocessing import ensure_distinct_pad_token
from ..deepseek_baseline.config import DeepseekConfig as BaselineConfig
from ..deepseek_dynamics_routing.config import DeepseekConfig as RoutingConfig
from ..deepseek_dynamics_routing.model import DeepseekForCausalLM as RoutingModel
from ..precision_utils import detect_precision


def resolve_model_classes(metadata):
    """Pick model/config classes from pre-read metadata, never from weights."""
    fmt = str(metadata.get("model_format", "") or "").lower()
    routing = str(metadata.get("routing_type", "") or "").lower()
    if fmt == "deepseek_baseline" or routing == "topk":
        return BaselineModel, BaselineConfig
    if not fmt and not routing:
        # Older baseline checkpoints predate model_format/routing_type in
        # config.json and compaction_metadata.json; baseline configs never
        # have max_active_k or experts_per_layer.
        if "max_active_k" not in metadata and "experts_per_layer" not in metadata:
            return BaselineModel, BaselineConfig
    return RoutingModel, RoutingConfig


def load_model_and_tokenizer(model_path, device=None, training=False):
    """Load a baseline or (compacted) DYNMoE checkpoint for evaluation."""
    metadata = read_metadata(model_path)
    model_class, config_class = resolve_model_classes(metadata)

    config = config_class.from_pretrained(model_path)
    attach_metadata_to_config(config, model_path)
    for idx in config_moe_layer_indices(config):
        if int(config_experts_for_layer(config, idx)) <= 0:
            raise ValueError(
                f"Invalid E_l for MoE layer {idx}: "
                f"{config_experts_for_layer(config, idx)}"
            )

    if not issubclass(model_class, GenerationMixin):
        model_class = type(
            model_class.__name__, (model_class, GenerationMixin),
            {"__module__": model_class.__module__},
        )
        print(f"Patched {model_class.__name__} with GenerationMixin.")

    # Evaluation dtype follows the same A100 BF16 / T4 FP16 rule as training.
    precision = detect_precision(device)
    torch_dtype = precision["torch_dtype"] if precision["name"] != "fp32" else torch.float32
    model = model_class.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch_dtype,
        ignore_mismatched_sizes=False,
    )
    model.config.use_cache = False if training else True
    model.train() if training else model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    ensure_distinct_pad_token(tokenizer)
    emb = model.get_input_embeddings()
    if emb is not None and len(tokenizer) > emb.weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id

    from .routing_metrics import experts_per_layer

    per_layer = experts_per_layer(model)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"Loaded {model_class.__name__} from {model_path} "
        f"({total_params:,} parameters, E_l={per_layer}, "
        f"dtype={next(model.parameters()).dtype}, format={metadata.get('model_format')})"
    )
    return model, tokenizer


__all__ = ["load_model_and_tokenizer", "resolve_model_classes"]
