"""Evaluation package with lazy public exports."""
from __future__ import annotations

import importlib

__all__ = [
    "run_evaluate",
    "evaluate_all_finetuned_models",
    "evaluate_model",
    "load_cached_evaluation_json",
    "save_evaluation_json",
    "evaluation_fingerprint",
    "EVAL_PARAMS",
    "MINIPILE_PATH",
    "FINAL_FT_BASELINE",
    "FINAL_FT_DYNMOE_ROUTING",
    "routing_metrics",
]

_ATTRS = {
    "EVAL_PARAMS": (".config", "EVAL_PARAMS"),
    "MINIPILE_PATH": (".config", "MINIPILE_PATH"),
    "FINAL_FT_BASELINE": (".config", "FINAL_FT_BASELINE"),
    "FINAL_FT_DYNMOE_ROUTING": (".config", "FINAL_FT_DYNMOE_ROUTING"),
    "evaluation_fingerprint": (".cache_utils", "evaluation_fingerprint"),
    "load_cached_evaluation_json": (".cache_utils", "load_cached_evaluation_json"),
    "save_evaluation_json": (".cache_utils", "save_evaluation_json"),
    "evaluate_model": (".evaluation", "evaluate_model"),
    "run_evaluate": (".evaluation_runner", "run_evaluate"),
    "evaluate_all_finetuned_models": (".evaluation_runner", "evaluate_all_finetuned_models"),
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
