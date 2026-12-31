"""Evaluation cache fingerprinting.

Cached evaluation JSON (``evaluation_baseline.json`` /
``evaluation_routing.json``) may only be reused when neither the evaluation /
model code nor the checkpoint has changed.  The fingerprint is stored in a
small ``<json>.meta.json`` sidecar so the result JSON stays a flat
``metric -> value`` mapping compatible with the comparison notebook.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Optional

import torch

CACHE_SCHEMA_VERSION = 3

_CODE_FILES = (
    "evaluation/evaluation.py",
    "evaluation/model_loading.py",
    "evaluation/evaluation_runner.py",
    "evaluation/cache_utils.py",
    "training_utils/routing_metrics.py",
    "fine_tuning_utils/routing_metrics.py",
    "evaluation/routing_metrics.py",
    "checkpoint_metadata.py",
    "precision_utils.py",
    "cache_compat.py",
    "baseline_compat.py",
    "data_preprocessing/preprocessing.py",
    "deepseek_dynamics_routing/model.py",
    "deepseek_dynamics_routing/config.py",
    "deepseek_dynamics_routing/adaptive_tuning.py",
    "deepseek_dynamics_routing/moe_contract.py",
    "deepseek_dynamics_routing/stage_utils.py",
    "deepseek_baseline/model.py",
    "deepseek_baseline/config.py",
)


def _package_root() -> str:
    # .../source/evaluation/cache_utils.py -> .../source
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_fingerprint() -> str:
    root = _package_root()
    digest = hashlib.sha256()
    for relative in _CODE_FILES:
        path = os.path.join(root, relative.replace("/", os.sep))
        digest.update(relative.encode("utf-8"))
        if os.path.isfile(path):
            digest.update(_sha256_file(path).encode("ascii"))
        else:
            digest.update(b"missing")
    # Torch/transformers major versions can change numerics as well.
    digest.update(str(getattr(torch, "__version__", "")).encode("utf-8"))
    try:
        import transformers

        digest.update(str(getattr(transformers, "__version__", "")).encode("utf-8"))
    except Exception:
        pass
    return digest.hexdigest()


def checkpoint_fingerprint(model_path: str) -> Dict[str, Any]:
    if not model_path or not os.path.isdir(model_path):
        return {"path": str(model_path), "exists": False}
    entries = []
    for name in sorted(os.listdir(model_path)):
        path = os.path.join(model_path, name)
        if not os.path.isfile(path):
            continue
        try:
            stat = os.stat(path)
            entries.append(
                {
                    "name": name,
                    "size": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                }
            )
        except OSError:
            continue
    digest = hashlib.sha256()
    # Hash the small structural files fully so metadata edits always invalidate.
    for name in ("config.json", "compaction_metadata.json"):
        path = os.path.join(model_path, name)
        if os.path.isfile(path):
            digest.update(name.encode("utf-8"))
            digest.update(_sha256_file(path).encode("ascii"))
    return {
        "path": os.path.abspath(model_path),
        "exists": True,
        "files": entries,
        "structure_sha256": digest.hexdigest(),
    }


def dataset_fingerprint(data_path: str) -> Dict[str, Any]:
    """Fingerprint an Arrow/HF dataset directory by file metadata and hashes."""
    if not data_path or not os.path.isdir(data_path):
        return {"path": str(data_path), "exists": False}
    digest = hashlib.sha256()
    entries = []
    for root, _, files in os.walk(data_path):
        for name in sorted(files):
            path = os.path.join(root, name)
            try:
                stat = os.stat(path)
            except OSError:
                continue
            relative = os.path.relpath(path, data_path).replace(os.sep, "/")
            entries.append(
                {
                    "name": relative,
                    "size": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                }
            )
            digest.update(relative.encode("utf-8"))
            digest.update(str(int(stat.st_size)).encode("ascii"))
            digest.update(str(int(stat.st_mtime_ns)).encode("ascii"))
    return {
        "path": os.path.abspath(data_path),
        "exists": True,
        "files": sorted(entries, key=lambda item: item["name"]),
        "structure_sha256": digest.hexdigest(),
    }


def _normalise_context(eval_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not eval_context:
        return {}
    try:
        return json.loads(json.dumps(eval_context, sort_keys=True, default=str))
    except (TypeError, ValueError):
        return {"repr": repr(eval_context)}


def evaluation_fingerprint(
    model_path: str,
    eval_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "schema": CACHE_SCHEMA_VERSION,
        "code_sha256": code_fingerprint(),
        "checkpoint": checkpoint_fingerprint(model_path),
        "eval_context": _normalise_context(eval_context),
    }


def _meta_path(results_path: str) -> str:
    return results_path + ".meta.json"


def save_evaluation_json(
    results: Dict[str, Any],
    results_path: str,
    model_path: Optional[str] = None,
    eval_context: Optional[Dict[str, Any]] = None,
) -> None:
    """Write flat results and a sidecar fingerprint."""
    directory = os.path.dirname(os.path.abspath(results_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    meta = evaluation_fingerprint(
        model_path or results.get("Model Path", ""), eval_context=eval_context
    )
    with open(_meta_path(results_path), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)


def load_cached_evaluation_json(
    results_path: str,
    model_path: Optional[str] = None,
    eval_context: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Return cached results only if code/checkpoint/eval context match.

    Missing results, missing sidecar metadata, schema mismatch, code changes,
    checkpoint changes, or evaluation-data/parameter changes all invalidate the
    cache (returns ``None``).
    """
    if not results_path or not os.path.isfile(results_path):
        return None
    meta_file = _meta_path(results_path)
    if not os.path.isfile(meta_file):
        print(f"[cache] {results_path} has no fingerprint sidecar; recomputing.")
        return None
    try:
        with open(meta_file, "r", encoding="utf-8") as handle:
            cached_meta = json.load(handle)
        with open(results_path, "r", encoding="utf-8") as handle:
            results = json.load(handle)
    except (OSError, ValueError) as exc:
        print(f"[cache] Could not read cached evaluation ({exc}); recomputing.")
        return None
    current_meta = evaluation_fingerprint(
        model_path or results.get("Model Path", ""), eval_context=eval_context
    )
    if cached_meta != current_meta:
        print(f"[cache] {results_path} is stale (code/checkpoint/eval changed); recomputing.")
        return None
    return results


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "code_fingerprint",
    "checkpoint_fingerprint",
    "dataset_fingerprint",
    "evaluation_fingerprint",
    "save_evaluation_json",
    "load_cached_evaluation_json",
]
