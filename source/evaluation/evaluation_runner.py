"""MiniPile evaluation runner."""
import gc
import os
import random
import warnings

import pandas as pd
import torch
from datasets import load_from_disk

from .cache_utils import (
    dataset_fingerprint,
    load_cached_evaluation_json,
    save_evaluation_json,
)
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


def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _subset_for_testing(dataset, ratio=1.0, max_samples=None, seed=44):
    """Optionally keep a fraction or a fixed number of MiniPile rows.

    The test split is ordered by pile set, so taking the first ``keep`` rows
    would evaluate a handful of domains instead of a random slice.  Draw with a
    fixed seed so every model still sees the same rows.
    """
    total = len(dataset)
    if max_samples is not None:
        keep = min(total, int(max_samples))
    elif 0 < float(ratio) < 1.0:
        keep = max(1, int(total * float(ratio)))
    else:
        return dataset
    if keep >= total:
        return dataset
    indices = sorted(random.Random(seed).sample(range(total), keep))
    return dataset.select(indices)


def _load_minipile(data_file_path=MINIPILE_PATH, ratio=1.0, max_samples=None):
    if not os.path.isdir(data_file_path):
        raise FileNotFoundError(
            f"MiniPile not found at {data_file_path}. Run the preprocessing cell first."
        )
    dataset = load_from_disk(data_file_path)
    return _subset_for_testing(dataset, ratio, max_samples)


def run_evaluate(model_path, label="Fine-tuned Model", **kwargs):
    """Evaluate one fine-tuned model on the MiniPile test split."""
    print("=" * 60)
    print(f"EVALUATING: {label}")
    print(f"Model path: {model_path}")
    print("=" * 60)

    params = EVAL_PARAMS.copy()
    for key in list(kwargs):
        if key in params:
            params[key] = kwargs.pop(key)

    data_file_path = kwargs.pop("data_file_path", None) or MINIPILE_PATH
    results_json = kwargs.pop("results_json", None)
    use_cache = bool(kwargs.pop("use_cache", True))
    eval_sample_ratio = params.pop("eval_sample_ratio", 1.0)
    eval_max_samples = params.pop("eval_max_samples", None)
    print(f"Evaluation params: {params}")
    eval_context = {
        "params": dict(params),
        "eval_sample_ratio": eval_sample_ratio,
        "eval_max_samples": eval_max_samples,
        "subset_seed": 44,
        "dataset": dataset_fingerprint(data_file_path),
    }

    if results_json and use_cache:
        cached = load_cached_evaluation_json(
            results_json, model_path, eval_context=eval_context
        )
        if cached is not None:
            print(f"Using current cached evaluation from {results_json}")
            print("\n" + "=" * 80)
            print(f"EVALUATION SUMMARY: {label}")
            print("=" * 80)
            print(pd.DataFrame([cached]).to_string(index=False))
            print("=" * 80)
            return cached

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Metadata is read before constructing layers, so compacted checkpoints
    # are built with their exact per-layer E_l.
    model, tokenizer = load_model_and_tokenizer(model_path, device=device, training=False)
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
    results["Model Path"] = str(model_path)

    del model, tokenizer
    clear_gpu_memory()

    if results_json:
        # Fingerprint sidecar invalidates stale JSON after code/checkpoint,
        # evaluation-parameter, or dataset changes.
        save_evaluation_json(
            results, results_json, model_path, eval_context=eval_context
        )

    print("\n" + "=" * 80)
    print(f"EVALUATION SUMMARY: {label}")
    print("=" * 80)
    print(pd.DataFrame([results]).to_string(index=False))
    print("=" * 80)
    return results


def evaluate_all_finetuned_models(**kwargs):
    """Evaluate both final fine-tuned checkpoints."""
    print("\n" + "#" * 80)
    print("# RUNNING ALL FINE-TUNED MODEL EVALUATIONS")
    print("#" * 80)

    run_evaluate(FINAL_FT_BASELINE, label="Baseline Fine-Tuned", **kwargs)
    run_evaluate(FINAL_FT_DYNMOE_ROUTING, label="DYNMoE Routing Fine-Tuned", **kwargs)
