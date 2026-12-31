"""Training utilities package with lazy public exports.

Lazy attribute loading prevents circular imports when submodules (e.g.
``training_utils.routing_metrics``) are imported by model packages before the
training runner is initialised.
"""
from __future__ import annotations

import importlib

__all__ = [
    "training_runner",
    "config",
    "monitoring",
    "summarization",
    "save_model",
    "routing_metrics",
    "run_training",
    "BaselineModel",
    "BaselineConfig",
    "DynmoeModel",
    "DynmoeConfig",
    "OUTPUT_BASELINE",
    "OUTPUT_DEEPSEEK_DYNMOE",
    "ResourceMonitorCallback",
    "MoEMetricsCallback",
    "print_training_summary",
]

_ATTRS = {
    "run_training": (".training_runner", "run_training"),
    "BaselineModel": (".training_runner", "BaselineModel"),
    "BaselineConfig": (".training_runner", "BaselineConfig"),
    "DynmoeModel": (".training_runner", "DynmoeModel"),
    "DynmoeConfig": (".training_runner", "DynmoeConfig"),
    "OUTPUT_BASELINE": (".config", "OUTPUT_BASELINE"),
    "OUTPUT_DEEPSEEK_DYNMOE": (".config", "OUTPUT_DEEPSEEK_DYNMOE"),
    "ResourceMonitorCallback": (".monitoring", "ResourceMonitorCallback"),
    "MoEMetricsCallback": (".monitoring", "MoEMetricsCallback"),
    "load_monitoring_metrics": (".monitoring", "load_monitoring_metrics"),
    "plot_training_comparison": (".monitoring", "plot_training_comparison"),
    "print_monitoring_summary": (".monitoring", "print_monitoring_summary"),
    "print_training_summary": (".summarization", "print_training_summary"),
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
