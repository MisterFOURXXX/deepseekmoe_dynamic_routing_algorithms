import gc
import json
import os
import warnings

import pandas as pd
import torch
from datasets import load_from_disk

try:
    from ..config import (
        EVAL_PARAMS, FINAL_FT_BASELINE, FINAL_FT_DYNMOE_ROUTING, MINIPILE_PATH,
    )
except ImportError:
    from .config import (
        EVAL_PARAMS, FINAL_FT_BASELINE, FINAL_FT_DYNMOE_ROUTING, MINIPILE_PATH,
    )

from .evaluation import evaluate_model
from .model_loading import load_model_and_tokenizer

os.environ["HF_DATASETS_DISABLE_DILL"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# Cache locations 
def _candidate_dirs():
    dirs = []
    if MINIPILE_PATH:
        base = os.path.dirname(os.path.abspath(MINIPILE_PATH))
        dirs.append(base)                    # dataset/
        dirs.append(os.path.dirname(base))   # repo root
    dirs.append(os.getcwd())
    seen, out = set(), []
    for d in dirs:
        if d and d not in seen:
            seen.add(d)
            out.append(d)
    return out


# Per-role files: the reliable path across kernel restarts.  Each model
# writes its own file; the loader merges them.
_ROLE_FILES = {
    "baseline": tuple(
        os.path.join(d, "evaluation_baseline.json") for d in _candidate_dirs()
    ),
    "routing": tuple(
        os.path.join(d, "evaluation_routing.json") for d in _candidate_dirs()
    ),
}

_COMBINED_CANDIDATES = tuple(
    os.path.join(d, "eval_results.json") for d in _candidate_dirs()
)

RESULTS_PATH = _COMBINED_CANDIDATES[0]


# Utilities
def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _subset_for_testing(dataset, ratio=1.0, max_samples=None):
    total = len(dataset)
    if max_samples is not None:
        keep = min(total, int(max_samples))
    elif 0 < float(ratio) < 1.0:
        keep = max(1, int(total * float(ratio)))
    else:
        keep = total
    return dataset.select(range(keep)) if keep < total else dataset


def _load_minipile(data_file_path=MINIPILE_PATH, ratio=1.0, max_samples=None):
    if not os.path.isdir(data_file_path):
        raise FileNotFoundError(
            f"MiniPile not found at {data_file_path}. Run the preprocessing cell first."
        )
    dataset = load_from_disk(data_file_path)
    return _subset_for_testing(dataset, ratio, max_samples)


# Role detection
def _detect_role(model_path, label=""):
    """Infer 'baseline' vs 'routing' from the path or label."""
    text = f"{model_path} {label}".lower()
    if "dynmoe" in text or "routing" in text:
        return "routing"
    if "baseline" in text:
        return "baseline"
    return None


# Cache I/O
def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def _save_role_result(role, result):
    """Persist one model's result to its role file (survives kernel restart)."""
    if role not in _ROLE_FILES:
        raise ValueError(
            f"unknown role {role!r}; expected 'baseline' or 'routing'"
        )
    path = _ROLE_FILES[role][0]
    _write_json(path, result)
    print(f"Saved {role} result to {path}")
    return path


def _load_role_result(role):
    for path in _ROLE_FILES.get(role, ()):
        if os.path.exists(path):
            data = _read_json(path)
            if data is not None:
                return data, path
    return None, None


def _save_results(results, path=None):
    """Persist the combined {baseline, routing} dict (back-compat helper)."""
    if path is None:
        path = RESULTS_PATH
    _write_json(path, results)
    print(f"Saved combined evaluation results to {path}")
    return path


def _load_saved_results():
    """Return the cached {baseline, routing} dict, or None if incomplete."""
    combined = {}
    found_paths = {}

    # Per-role files first (each model saves its own file).
    for role in ("baseline", "routing"):
        data, path = _load_role_result(role)
        if data is not None:
            combined[role] = data
            found_paths[role] = path

    if "baseline" in combined and "routing" in combined:
        print(
            "Loaded cached results:\n"
            f"  baseline <- {found_paths['baseline']}\n"
            f"  routing  <- {found_paths['routing']}"
        )
        return combined

    # Fall back to a combined file if any exists.
    for path in _COMBINED_CANDIDATES:
        payload = _read_json(path) if os.path.exists(path) else None
        if (
            isinstance(payload, dict)
            and "baseline" in payload
            and "routing" in payload
        ):
            print(f"Loaded cached evaluation results from {path}")
            return payload

    if combined:
        # Only one role on disk — say which so the user knows what to run.
        print(
            "[evaluate] partial cache on disk: found "
            + ", ".join(f"{r} <- {p}" for r, p in found_paths.items())
            + ". Missing: "
            + ", ".join(r for r in ("baseline", "routing") if r not in combined)
        )
        return None

    return None


# Public API 
def run_evaluate(model_path, label="Fine-tuned Model", role=None, **kwargs):
    """Evaluate one model and persist its result to a per-role file.

    ``role`` is ``"baseline"`` or ``"routing"``.  When omitted, it is
    inferred from the model path / label; if that fails, the result is only
    returned and not cached to disk.
    """
    print("=" * 60)
    print(f"EVALUATING: {label}")
    print(f"Model path: {model_path}")
    print("=" * 60)

    params = EVAL_PARAMS.copy()
    for key in list(kwargs):
        if key in params:
            params[key] = kwargs.pop(key)

    data_file_path = kwargs.pop("data_file_path", None) or MINIPILE_PATH
    eval_sample_ratio = params.pop("eval_sample_ratio", 1.0)
    eval_max_samples = params.pop("eval_max_samples", None)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model_and_tokenizer(model_path)
    model = model.to(device).eval()

    dataset = _load_minipile(data_file_path, eval_sample_ratio, eval_max_samples)
    print(
        f"  MiniPile : {len(dataset):,} samples "
        f"(sample_ratio={eval_sample_ratio}, max_samples={eval_max_samples})"
    )

    results = evaluate_model(
        model=model, tokenizer=tokenizer, dataset=dataset,
        device=device, **params,
    )

    del model, tokenizer
    clear_gpu_memory()

    # Persist this role's result so it survives a kernel restart.
    if role is None:
        role = _detect_role(model_path, label)
    if role in _ROLE_FILES:
        _save_role_result(role, results)
    else:
        print(
            "[evaluate] role not detected from path/label; result not "
            "cached. Pass role='baseline' or role='routing' to persist it."
        )

    print("\n" + "=" * 80)
    print(f"EVALUATION SUMMARY: {label}")
    print("=" * 80)
    print(pd.DataFrame([results]).to_string(index=False))
    print("=" * 80)
    return results


def evaluate_all_finetuned_models(**kwargs):
    """Run both evaluations, persist per-role files and a combined file."""
    print("\n" + "#" * 80)
    print("# RUNNING ALL FINE-TUNED MODEL EVALUATIONS")
    print("#" * 80)

    baseline_results = run_evaluate(
        FINAL_FT_BASELINE, label="Baseline Fine-Tuned",
        role="baseline", **kwargs
    )
    routing_results = run_evaluate(
        FINAL_FT_DYNMOE_ROUTING, label="DYNMoE Routing Fine-Tuned",
        role="routing", **kwargs
    )

    results = {"baseline": baseline_results, "routing": routing_results}
    _save_results(results)
    return results


def load_evaluation_results(force_rerun=False, **kwargs):
    """Return cached {baseline, routing}, or run whatever is missing.

    * Both per-role files exist → return them without loading a model.
    * Only one per-role file exists → evaluate only the missing role.
    * Neither exists → run both.
    """
    if not force_rerun:
        saved = _load_saved_results()
        if saved is not None:
            return saved

        # Evaluate only the missing role(s) so a kernel restart between
        # the two model runs does not force re-evaluating the first one.
        combined = {}
        for role in ("baseline", "routing"):
            data, _ = _load_role_result(role)
            if data is not None:
                combined[role] = data

        if combined and "baseline" not in combined:
            print("[evaluate] evaluating only: baseline")
            combined["baseline"] = run_evaluate(
                FINAL_FT_BASELINE, label="Baseline Fine-Tuned",
                role="baseline", **kwargs
            )
        if combined and "routing" not in combined:
            print("[evaluate] evaluating only: routing")
            combined["routing"] = run_evaluate(
                FINAL_FT_DYNMOE_ROUTING, label="DYNMoE Routing Fine-Tuned",
                role="routing", **kwargs
            )
        if "baseline" in combined and "routing" in combined:
            _save_results(combined)
            return combined

    return evaluate_all_finetuned_models(**kwargs)