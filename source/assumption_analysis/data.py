"""Held-out, domain-labelled analysis datasets without train/test leakage.

Dataset policy (ACM SAC-safe):

* SlimPajama analysis uses the **official ``validation`` split** of
  ``DKYoon/SlimPajama-6B`` (or optionally its official ``test`` split).  The
  repository's ``build_slimpajama`` only reads ``split="train"`` to create all
  pretraining/fine-tuning splits, so the official validation/test rows are
  never seen by training, fine-tuning, or the MiniPile decontamination index.
  The domain label is ``meta["redpajama_set_name"]``.
* MiniPile analysis uses the **official ``test`` split** only.  If the repo's
  processed ``PATHS["minipile"]`` exists it is reused directly (it was already
  decontaminated against SlimPajama and Cochran-sampled by
  ``build_minipile``); otherwise the raw test split is decontaminated with the
  same SHA-256 hash index before sampling.

Sampling/preprocessing follows the repository conventions: deterministic
seeds, proportional stratified allocation by SlimPajama domain
(``domain_shares_from_counts`` + ``allocate_with_capacity``), the same
DeepSeekMoE tokenizer, truncation to ``max_seq_len`` and
``return_attention_mask=True``.  Analysis caches are written under
``DATASET_ROOT/analysis`` so training splits are never modified.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
from datasets import Dataset, load_dataset, load_from_disk
from transformers import AutoTokenizer

from ..data_preprocessing.config import (
    BENCH_SAMPLE_RATIO,
    DATASET_ROOT,
    DEDUP_HASH_FILE,
    DEFAULT_TOKENIZER_PATH,
    HF_TOKEN,
    MINORITY_CONFIDENCE,
    MINORITY_MARGIN_ERROR,
    PATHS,
    TOKENIZER_NAME,
)
from ..data_preprocessing.statistical_sample import (
    allocate_with_capacity,
    benchmark_sample_size,
    domain_shares_from_counts,
    subsample_size,
)

ANALYSIS_ROOT = os.path.join(DATASET_ROOT, "analysis")
SLIMPAJAMA_DATASET_NAME = "DKYoon/SlimPajama-6B"
MINIPILE_DATASET_NAME = "JeanKaddour/minipile"
SLIMPAJAMA_ALLOWED_SPLITS = ("validation", "test")
MINIPILE_ALLOWED_SPLITS = ("test",)
DEFAULT_ANALYSIS_SEED = 44


def _load_tokenizer():
    local_config = os.path.join(DEFAULT_TOKENIZER_PATH, "tokenizer_config.json")
    if os.path.exists(local_config):
        tokenizer = AutoTokenizer.from_pretrained(
            DEFAULT_TOKENIZER_PATH, trust_remote_code=True, use_fast=True
        )
    else:
        if HF_TOKEN:
            try:
                from huggingface_hub import login

                login(token=HF_TOKEN)
            except Exception:
                pass
        os.makedirs(DEFAULT_TOKENIZER_PATH, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER_NAME, trust_remote_code=True, use_fast=True
        )
        tokenizer.save_pretrained(DEFAULT_TOKENIZER_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def _cache_path(name: str, max_seq_len: int) -> str:
    return os.path.join(ANALYSIS_ROOT, f"{name}_len{int(max_seq_len)}")


def _meta_path(cache_dir: str) -> str:
    return cache_dir + ".meta.json"


def _cache_matches(cache_dir: str, params: Dict[str, Any]) -> bool:
    if not os.path.isdir(cache_dir):
        return False
    meta_path = _meta_path(cache_dir)
    if not os.path.isfile(meta_path):
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            stored = json.load(handle)
    except (OSError, ValueError):
        return False
    return stored == params


def _save_cache(ds: Dataset, cache_dir: str, params: Dict[str, Any]) -> Dataset:
    os.makedirs(os.path.dirname(cache_dir), exist_ok=True)
    ds.save_to_disk(cache_dir)
    with open(_meta_path(cache_dir), "w", encoding="utf-8") as handle:
        json.dump(params, handle, indent=2, sort_keys=True)
    return ds


def _tokenize_with_domain(
    ds: Dataset, tokenizer, max_seq_len: int, num_proc: int = 1
) -> Dataset:
    """Tokenise while keeping the ``domain`` string column."""
    keep = [c for c in ("text", "domain") if c in ds.column_names]
    ds = ds.select_columns(keep)

    def _tok(batch):
        enc = tokenizer(
            batch["text"],
            truncation=True,
            max_length=int(max_seq_len),
            padding=False,
            return_attention_mask=True,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }

    remove = ["text"]
    return ds.map(
        _tok,
        batched=True,
        batch_size=4096,
        num_proc=max(1, int(num_proc)),
        remove_columns=remove,
        desc="Tokenizing analysis dataset",
    )


def _domain_positions(domain_list: List[str]) -> Dict[str, np.ndarray]:
    buckets: Dict[str, List[int]] = {}
    for idx, domain in enumerate(domain_list):
        buckets.setdefault(str(domain or "Unknown"), []).append(idx)
    return {d: np.asarray(v, dtype=np.int64) for d, v in buckets.items()}


def _proportional_stratified_indices(
    domains: List[str],
    sample_ratio: float = 1.0,
    max_samples: Optional[int] = None,
    seed: int = DEFAULT_ANALYSIS_SEED,
) -> np.ndarray:
    """Deterministic proportional stratified subset (repo-style allocation)."""
    total = len(domains)
    if total == 0:
        return np.empty(0, dtype=np.int64)
    ratio = float(sample_ratio)
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"sample_ratio must be in (0, 1], got {sample_ratio}")
    if max_samples is not None:
        target = min(total, max(1, int(max_samples)))
    elif ratio < 1.0:
        target = subsample_size(total, ratio)
    else:
        return np.arange(total, dtype=np.int64)
    if target >= total:
        return np.arange(total, dtype=np.int64)

    positions = _domain_positions(domains)
    counts = Counter({d: int(len(v)) for d, v in positions.items()})
    shares = domain_shares_from_counts(counts)
    allocation = allocate_with_capacity(target, shares, counts)
    rng = np.random.default_rng(int(seed))
    chosen: List[np.ndarray] = []
    for domain, n in allocation.items():
        if n <= 0:
            continue
        pool = positions.get(domain)
        if pool is None or pool.size == 0:
            continue
        n = min(int(n), int(pool.size))
        chosen.append(pool[rng.choice(pool.size, size=n, replace=False)])
    if not chosen:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(chosen))


def _extract_slimpajama_domains(ds: Dataset) -> Dataset:
    """Return a dataset with ``text`` and ``domain`` columns only."""
    columns = list(ds.column_names)
    if "meta" in columns:
        def _label(batch):
            metas = batch["meta"]
            return {
                "domain": [
                    str((meta or {}).get("redpajama_set_name", "Unknown"))
                    for meta in metas
                ]
            }

        remove = [c for c in columns if c != "text"]
        return ds.map(_label, batched=True, remove_columns=remove)
    if "redpajama_set_name" in columns:
        return ds.rename_column("redpajama_set_name", "domain").select_columns(["text", "domain"])
    if "domain" in columns:
        return ds.select_columns(["text", "domain"])
    out = ds.select_columns(["text"])
    return out.add_column("domain", ["Unknown"] * len(out))


def _internet_minipile_clean_sample(
    ds: Dataset,
    max_seq_len: int,
    sample_ratio: float = 1.0,
    max_samples: Optional[int] = None,
    seed: int = DEFAULT_ANALYSIS_SEED,
) -> Dataset:
    """Decontaminate raw MiniPile test data like ``build_minipile``."""
    if os.path.isfile(DEDUP_HASH_FILE):
        known = np.load(DEDUP_HASH_FILE)
        digests = np.empty(len(ds), dtype=np.int64)
        for i, text in enumerate(ds["text"]):
            digests[i] = int.from_bytes(
                hashlib.sha256(str(text).encode("utf-8")).digest()[:8],
                "little",
                signed=True,
            )
        clean = np.flatnonzero(~np.isin(digests, known))
    else:
        clean = np.arange(len(ds), dtype=np.int64)

    clean_pool = ds.select(clean.tolist())
    total = len(clean_pool)
    if max_samples is not None:
        target = min(total, max(1, int(max_samples)))
    elif float(sample_ratio) < 1.0:
        target = min(total, subsample_size(total, float(sample_ratio)))
    else:
        # Mirror build_minipile's Cochran sizing (p=0.5) if the canonical
        # processed split is unavailable.
        cochran_n, _ = benchmark_sample_size(
            total,
            margin_of_error=MINORITY_MARGIN_ERROR,
            confidence=MINORITY_CONFIDENCE,
            cap=min(total, subsample_size(total, BENCH_SAMPLE_RATIO))
            if float(BENCH_SAMPLE_RATIO) < 1.0 else None,
        )
        target = min(total, int(cochran_n))
    if target >= total:
        picked = np.arange(total, dtype=np.int64)
    else:
        rng = np.random.default_rng(int(seed))
        picked = np.sort(rng.choice(total, size=target, replace=False))
    return clean_pool.select(picked.tolist())


def prepare_slimpajama_analysis(
    max_seq_len: int = 512,
    sample_ratio: float = 1.0,
    max_samples: Optional[int] = None,
    seed: int = DEFAULT_ANALYSIS_SEED,
    force_rebuild: bool = False,
    split: str = "validation",
    num_proc: int = 1,
    tokenizer=None,
    raw_dataset: Optional[Dataset] = None,
) -> Dataset:
    """Build/load a held-out, domain-labelled SlimPajama analysis dataset.

    Uses ONLY the official ``validation`` (default) or ``test`` split — never
    ``train`` (training leakage guard).  Tokens are cached under
    ``DATASET_ROOT/analysis``; training splits are untouched.
    """
    if split not in SLIMPAJAMA_ALLOWED_SPLITS:
        raise ValueError(
            f"Use an official held-out SlimPajama split {SLIMPAJAMA_ALLOWED_SPLITS}, "
            f"got {split!r}; 'train' is forbidden for analysis (leakage)."
        )
    max_seq_len = int(max_seq_len)
    params = {
        "source": "SlimPajama",
        "dataset": SLIMPAJAMA_DATASET_NAME,
        "split": split,
        "max_seq_len": max_seq_len,
        "sample_ratio": round(float(sample_ratio), 8),
        "max_samples": None if max_samples is None else int(max_samples),
        "seed": int(seed),
    }
    cache_dir = _cache_path(f"slimpajama_{split}", max_seq_len)
    if not force_rebuild and raw_dataset is None and _cache_matches(cache_dir, params):
        print(f"[analysis] Loading cached {cache_dir}")
        return load_from_disk(cache_dir)

    if raw_dataset is None:
        print(f"[analysis] Loading {SLIMPAJAMA_DATASET_NAME} split={split!r} ...")
        raw = load_dataset(SLIMPAJAMA_DATASET_NAME, split=split)
    else:
        raw = raw_dataset
    labelled = _extract_slimpajama_domains(raw)
    indices = _proportional_stratified_indices(
        labelled["domain"], sample_ratio=sample_ratio, max_samples=max_samples, seed=seed
    )
    labelled = labelled.select(indices.tolist())
    tok = tokenizer if tokenizer is not None else _load_tokenizer()
    result = _tokenize_with_domain(labelled, tok, max_seq_len, num_proc=num_proc)
    if raw_dataset is None:
        _save_cache(result, cache_dir, params)
    print(
        f"[analysis] SlimPajama {split}: {len(result):,} sequences, "
        f"domains={sorted(set(result['domain']))}"
    )
    return result


def prepare_minipile_analysis(
    max_seq_len: int = 512,
    sample_ratio: float = 1.0,
    max_samples: Optional[int] = None,
    seed: int = DEFAULT_ANALYSIS_SEED,
    force_rebuild: bool = False,
    split: str = "test",
    num_proc: int = 1,
    tokenizer=None,
    raw_dataset: Optional[Dataset] = None,
) -> Dataset:
    """Build/load a held-out, decontaminated MiniPile test analysis dataset.

    Only the official ``test`` split is accepted.  Reuses the repo's already
    processed/decontaminated ``PATHS['minipile']`` when present.
    """
    if split not in MINIPILE_ALLOWED_SPLITS:
        raise ValueError(
            f"Use the official MiniPile test split only, got {split!r}; "
            "train/validation are forbidden for analysis (leakage)."
        )
    max_seq_len = int(max_seq_len)
    params = {
        "source": "MiniPile",
        "dataset": MINIPILE_DATASET_NAME,
        "split": split,
        "max_seq_len": max_seq_len,
        "sample_ratio": round(float(sample_ratio), 8),
        "max_samples": None if max_samples is None else int(max_samples),
        "seed": int(seed),
    }
    cache_dir = _cache_path("minipile_test", max_seq_len)
    if not force_rebuild and raw_dataset is None and _cache_matches(cache_dir, params):
        print(f"[analysis] Loading cached {cache_dir}")
        return load_from_disk(cache_dir)

    tok = tokenizer if tokenizer is not None else _load_tokenizer()
    canonical = PATHS.get("minipile")
    if raw_dataset is None and canonical and os.path.isdir(canonical):
        ds = load_from_disk(canonical)
        ds = ds.add_column("domain", ["MiniPile"] * len(ds))
        indices = _proportional_stratified_indices(
            ds["domain"], sample_ratio=sample_ratio, max_samples=max_samples, seed=seed
        )
        result = ds.select(indices.tolist())
    else:
        if raw_dataset is None:
            print(f"[analysis] Loading {MINIPILE_DATASET_NAME} split='test' ...")
            raw = load_dataset(MINIPILE_DATASET_NAME, split="test")
        else:
            raw = raw_dataset
        raw = raw.select_columns(["text"])
        clean = _internet_minipile_clean_sample(
            raw, max_seq_len=max_seq_len, sample_ratio=sample_ratio,
            max_samples=max_samples, seed=seed,
        )
        labelled = clean.add_column("domain", ["MiniPile"] * len(clean))
        result = _tokenize_with_domain(labelled, tok, max_seq_len, num_proc=num_proc)
    if raw_dataset is None:
        _save_cache(result, cache_dir, params)
    print(f"[analysis] MiniPile test: {len(result):,} sequences")
    return result


def summarize_analysis_dataset(ds: Dataset) -> List[Dict[str, Any]]:
    """Return per-domain row/token counts for notebook display."""
    rows: List[Dict[str, Any]] = []
    domains = ds["domain"] if "domain" in ds.column_names else ["Unknown"] * len(ds)
    groups: Dict[str, List[int]] = {}
    for i, d in enumerate(domains):
        groups.setdefault(str(d), []).append(i)
    for domain in sorted(groups):
        idx = groups[domain]
        seqs = len(idx)
        tokens = sum(len(ds["input_ids"][i]) for i in idx) if seqs else 0
        rows.append({"Domain": domain, "Sequences": seqs, "Tokens": int(tokens)})
    total_seqs = sum(r["Sequences"] for r in rows)
    rows.append({"Domain": "ALL", "Sequences": total_seqs, "Tokens": sum(r["Tokens"] for r in rows)})
    return rows


def prepare_analysis_datasets(
    max_seq_len: int = 512,
    slimpajama_split: str = "validation",
    slimpajama_sample_ratio: float = 1.0,
    slimpajama_max_samples: Optional[int] = None,
    include_minipile: bool = True,
    minipile_sample_ratio: float = 1.0,
    minipile_max_samples: Optional[int] = None,
    seed: int = DEFAULT_ANALYSIS_SEED,
    tokenizer=None,
):
    """Prepare the notebook's held-out SlimPajama (+ optional MiniPile) data."""
    slimpajama_ds = prepare_slimpajama_analysis(
        max_seq_len=max_seq_len,
        sample_ratio=slimpajama_sample_ratio,
        max_samples=slimpajama_max_samples,
        split=slimpajama_split,
        seed=seed,
        tokenizer=tokenizer,
    )
    minipile_ds = None
    if include_minipile:
        minipile_ds = prepare_minipile_analysis(
            max_seq_len=max_seq_len,
            sample_ratio=minipile_sample_ratio,
            max_samples=minipile_max_samples,
            split="test",
            seed=seed,
            tokenizer=tokenizer,
        )
    return slimpajama_ds, minipile_ds


def print_analysis_dataset_summary(slimpajama_ds: Dataset, minipile_ds=None):
    """Print (and display in notebooks) per-domain sequence/token counts."""
    import pandas as pd

    frames = []
    sl_rows = summarize_analysis_dataset(slimpajama_ds)
    for row in sl_rows:
        frames.append({"Source": "SlimPajama", **row})
    if minipile_ds is not None:
        for row in summarize_analysis_dataset(minipile_ds):
            frames.append({"Source": "MiniPile", **row})
    df = pd.DataFrame(frames)
    try:
        from IPython.display import display

        display(df)
    except Exception:
        print(df.to_string(index=False))
    return df


__all__ = [
    "ANALYSIS_ROOT",
    "SLIMPAJAMA_ALLOWED_SPLITS",
    "MINIPILE_ALLOWED_SPLITS",
    "prepare_slimpajama_analysis",
    "prepare_minipile_analysis",
    "prepare_analysis_datasets",
    "print_analysis_dataset_summary",
    "summarize_analysis_dataset",
]
