import json
import os

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.generation.utils import GenerationMixin

from ..deepseek_baseline.model import DeepseekForCausalLM as BaselineModel
from ..deepseek_dynamics_routing.model import DeepseekForCausalLM as RoutingModel

# Compatibility shims for the DynamicCache API used by the custom models.
if not hasattr(DynamicCache, "seen_tokens"):
    DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())

if not hasattr(DynamicCache, "get_max_length"):
    DynamicCache.get_max_length = lambda self: None

if not hasattr(DynamicCache, "get_usable_length"):
    def _get_usable_length(self, new_seq_length, layer_idx=0):
        max_length = self.get_max_length()
        previous = self.get_seq_length(layer_idx)
        if max_length is not None and previous + new_seq_length > max_length:
            return max_length - new_seq_length
        return previous
    DynamicCache.get_usable_length = _get_usable_length


_ROUTING_MARKERS = (
    "max_active_k",
    "min_active_k",
    "threshold_init",
    "router_bias_update_rate",
    "router_sync_interval",
)


def _resolve_classes(model_path):
    """Pick the model class from the checkpoint's config.json."""
    with open(os.path.join(model_path, "config.json"), "r") as handle:
        config = json.load(handle)
    return RoutingModel if any(key in config for key in _ROUTING_MARKERS) else BaselineModel


def load_model_and_tokenizer(model_path):
    """Load a fine-tuned baseline or routing checkpoint for evaluation."""
    model_class = _resolve_classes(model_path)

    if not issubclass(model_class, GenerationMixin):
        model_class = type(
            model_class.__name__,
            (model_class, GenerationMixin),
            {"__module__": model_class.__module__},
        )
        print(f"Patched {model_class.__name__} with GenerationMixin.")

    model = model_class.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    model.config.use_cache = True

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    total_params = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"Loaded {model_class.__name__} from {model_path} "
        f"({total_params:,} parameters, dtype={next(model.parameters()).dtype})"
    )
    return model, tokenizer