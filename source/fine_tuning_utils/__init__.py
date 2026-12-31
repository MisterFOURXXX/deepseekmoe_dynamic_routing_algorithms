"""Fine-tuning utilities package with lazy public exports."""
from __future__ import annotations

import importlib

__all__ = [
    "fine_tuning_runner",
    "config",
    "model_loading",
    "routing_metrics",
    "run_fine_tuning",
    "fine_tune_model",
    "load_model_and_tokenizer",
    "PRETRAINED_BASELINE",
    "OUTPUT_FT_BASELINE",
    "PRETRAINED_DYNMOE_ROUTING",
    "OUTPUT_FT_DYNMOE_ROUTING",
]

_ATTRS = {
    "run_fine_tuning": (".fine_tuning_runner", "run_fine_tuning"),
    "fine_tune_model": (".fine_tuning_runner", "fine_tune_model"),
    "load_model_and_tokenizer": (".model_loading", "load_model_and_tokenizer"),
    "PRETRAINED_BASELINE": (".config", "PRETRAINED_BASELINE"),
    "OUTPUT_FT_BASELINE": (".config", "OUTPUT_FT_BASELINE"),
    "PRETRAINED_DYNMOE_ROUTING": (".config", "PRETRAINED_DYNMOE_ROUTING"),
    "OUTPUT_FT_DYNMOE_ROUTING": (".config", "OUTPUT_FT_DYNMOE_ROUTING"),
}


def __getattr__(name):
    if name in _ATTRS:
        module_name, attr = _ATTRS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr)
        globals()[name] = value
        return value
    if name in __all__:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
