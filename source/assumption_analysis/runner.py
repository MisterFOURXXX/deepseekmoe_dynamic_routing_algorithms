"""Inference-only baseline assumption analysis (Excess Ratio, MaxVio, ΔNLL)."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorForLanguageModeling

from ..data_preprocessing.preprocessing import ensure_distinct_pad_token
from ..fine_tuning_utils.model_loading import load_model_and_tokenizer
from ..training_utils.routing_metrics import mean_max_vio, per_layer_max_vio
from .gate_controls import capture_gate_routing, top_r_gate_context
from .metrics import (
    marginal_loss_utility,
    oracle_k_star_per_token,
    routing_counts_from_indices,
    shifted_token_nll,
)


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _domain_groups(dataset) -> List[Tuple[str, Any]]:
    if "domain" in getattr(dataset, "column_names", []):
        domains = list(dataset["domain"])
        groups: Dict[str, List[int]] = {}
        for idx, domain in enumerate(domains):
            groups.setdefault(str(domain or "Unknown"), []).append(idx)
        return [
            (domain, dataset.select(groups[domain]))
            for domain in sorted(groups)
        ]
    return [("All", dataset)]


def _analyze_domain(
    model,
    tokenizer,
    subset,
    domain_name: str,
    source_name: str,
    top_r_values: Sequence[int],
    top_k: int,
    n_experts_per_layer: Sequence[int],
    batch_size: int,
    max_seq_len: int,
    tolerance: float,
    renormalize: bool,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False, pad_to_multiple_of=8
    )
    if hasattr(subset, "column_names"):
        keep = [c for c in ("input_ids", "attention_mask") if c in subset.column_names]
        if keep:
            subset = subset.select_columns(keep)
    loader = DataLoader(
        subset,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        drop_last=False,
    )
    counts = [np.zeros(int(e), dtype=np.float64) for e in n_experts_per_layer]
    kstar_hist = np.zeros(top_k + 1, dtype=np.int64)
    sum_kstar = 0.0
    n_target_tokens = 0
    n_input_tokens = 0
    sequences = 0
    batches = 0

    with torch.no_grad(), capture_gate_routing(model) as capture:
        for batch in loader:
            if max_batches is not None and batches >= int(max_batches):
                break
            batches += 1
            batch = _move_batch(batch, device)
            labels = batch["labels"]
            attention_mask = batch.get("attention_mask")
            sequences += int(labels.shape[0])
            if attention_mask is not None:
                n_input_tokens += int(attention_mask.sum().item())
            else:
                n_input_tokens += int(labels.numel())
            losses_by_r: List[torch.Tensor] = []
            valid = None
            for r in top_r_values:
                with top_r_gate_context(model, int(r), renormalize=renormalize):
                    capture.clear()
                    losses, valid = shifted_token_nll(model, batch)
                if int(r) == int(top_k):
                    for layer_idx, n_experts in enumerate(n_experts_per_layer):
                        idx = capture.latest.get(layer_idx)
                        layer_counts = routing_counts_from_indices(
                            idx, attention_mask, int(n_experts)
                        )
                        counts[layer_idx] += layer_counts.detach().cpu().numpy()
                losses_by_r.append(losses)
            assert valid is not None
            kstar = oracle_k_star_per_token(
                losses_by_r, valid, tolerance=tolerance
            )
            valid_k = kstar[valid]
            n_tokens_batch = int(valid_k.numel())
            if n_tokens_batch > 0:
                sum_kstar += float(valid_k.sum().item())
                n_target_tokens += n_tokens_batch
                hist_batch = torch.bincount(
                    valid_k.long().clamp(min=1, max=top_k), minlength=top_k + 1
                )
                kstar_hist += hist_batch.detach().cpu().numpy()

    per_layer_vio = per_layer_max_vio(counts)
    active_max_vio = mean_max_vio(counts)
    per_layer_avg_k = []
    for c in counts:
        total_c = float(c.sum())
        per_layer_avg_k.append(
            total_c / n_input_tokens if n_input_tokens > 0 else 0.0
        )
    mean_k_star = sum_kstar / n_target_tokens if n_target_tokens > 0 else float("nan")
    excess = (
        (float(top_k) - mean_k_star) / float(top_k)
        if np.isfinite(mean_k_star)
        else float("nan")
    )
    row = {
        "source": source_name,
        "domain": domain_name,
        "sequences": int(sequences),
        "input_tokens": int(n_input_tokens),
        "target_tokens": int(n_target_tokens),
        "mean_k_star": float(mean_k_star),
        "excess_assignment_ratio": float(excess),
        "k_star_histogram": {
            str(r): int(kstar_hist[r]) for r in range(1, top_k + 1)
        },
        "active_max_vio": float(active_max_vio),
        "per_layer_max_vio": [float(v) for v in per_layer_vio],
        "avg_active_k": float(np.mean(per_layer_avg_k)) if per_layer_avg_k else 0.0,
        "per_layer_avg_k": [float(v) for v in per_layer_avg_k],
    }
    return row, counts


def _overall_row(
    source_name: str,
    domain_rows: Sequence[Dict[str, Any]],
    counts: Sequence[np.ndarray],
    top_k: int,
) -> Dict[str, Any]:
    total_target = int(sum(r["target_tokens"] for r in domain_rows))
    total_input = int(sum(r["input_tokens"] for r in domain_rows))
    total_seq = int(sum(r["sequences"] for r in domain_rows))
    if total_target > 0:
        mean_k = float(
            sum(r["mean_k_star"] * r["target_tokens"] for r in domain_rows)
            / total_target
        )
    else:
        mean_k = float("nan")
    hist = {str(r): 0 for r in range(1, top_k + 1)}
    for row in domain_rows:
        for k, v in row["k_star_histogram"].items():
            hist[k] = hist.get(k, 0) + int(v)
    per_layer_vio = per_layer_max_vio(counts)
    active_max_vio = mean_max_vio(counts)
    per_layer_avg_k = [
        (float(np.asarray(c).sum()) / total_input if total_input > 0 else 0.0)
        for c in counts
    ]
    return {
        "source": source_name,
        "domain": "ALL (overall)",
        "sequences": total_seq,
        "input_tokens": total_input,
        "target_tokens": total_target,
        "mean_k_star": mean_k,
        "excess_assignment_ratio": (
            (float(top_k) - mean_k) / float(top_k)
            if np.isfinite(mean_k)
            else float("nan")
        ),
        "k_star_histogram": hist,
        "active_max_vio": float(active_max_vio),
        "per_layer_max_vio": [float(v) for v in per_layer_vio],
        "avg_active_k": float(np.mean(per_layer_avg_k)) if per_layer_avg_k else 0.0,
        "per_layer_avg_k": [float(v) for v in per_layer_avg_k],
    }


def _select_marginal_pairs(
    counts: Sequence[np.ndarray], top_n: int
) -> Tuple[List[Tuple[int, int]], List[float]]:
    candidates = []
    for layer_idx, c in enumerate(counts):
        arr = np.asarray(c, dtype=np.float64).ravel()
        total = float(arr.sum())
        if total <= 0:
            continue
        for expert_id, value in enumerate(arr):
            share = float(value) / total
            candidates.append((float(value), int(layer_idx), int(expert_id), share))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    selected = candidates[: max(0, int(top_n))]
    pairs = [(layer_idx, expert_id) for _, layer_idx, expert_id, _ in selected]
    shares = [share for _, _, _, share in selected]
    return pairs, shares


def _format_table(rows: Sequence[Dict[str, Any]], columns: Sequence[Tuple[str, str, str]]) -> str:
    """Simple aligned text table (the notebook also shows pandas DataFrames)."""
    header = [title for title, _, _ in columns]
    lines = [" | ".join(header)]
    lines.append("-+-".join("-" * max(8, len(h)) for h in header))
    for row in rows:
        cells = []
        for _, key, fmt in columns:
            value = row.get(key)
            if value is None:
                cells.append("n/a")
            else:
                try:
                    cells.append(fmt.format(value))
                except Exception:
                    cells.append(str(value))
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def run_baseline_assumption_analysis(
    model_path: str,
    slimpajama_dataset=None,
    minipile_dataset=None,
    device: Optional[Any] = None,
    batch_size: int = 8,
    max_seq_len: int = 512,
    tolerance: float = 0.01,
    renormalize: bool = True,
    top_r_values: Optional[Sequence[int]] = None,
    marginal_top_experts: int = 5,
    marginal_max_samples: int = 512,
    include_marginal: bool = True,
    max_batches_per_domain: Optional[int] = None,
    seed: int = 44,
    save_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full baseline analysis on prepared held-out datasets.

    Parameters
    ----------
    model_path:
        Path to a trained ``deepseek_baseline`` checkpoint (pre- or fine-tuned).
    slimpajama_dataset, minipile_dataset:
        Tokenised datasets from :func:`prepare_slimpajama_analysis` /
        :func:`prepare_minipile_analysis` (with a ``domain`` column).
    tolerance:
        Relative per-token loss tolerance for Oracle ``k*`` (default 0.01 = 1%).
    renormalize:
        Renormalise selected Top-r weights to sum to 1 (counterfactual protocol;
        applies to every r including the reference r=top_k).
    """
    if slimpajama_dataset is None and minipile_dataset is None:
        raise ValueError("Provide at least one prepared analysis dataset")

    model, tokenizer = load_model_and_tokenizer(
        model_path, device=device, training=False
    )
    device_t = torch.device(device) if device is not None else next(model.parameters()).device
    model = model.to(device_t).eval()
    ensure_distinct_pad_token(tokenizer)

    from ..training_utils.routing_metrics import get_moe_layers, layer_n_experts

    moe_layers = get_moe_layers(model)
    if not moe_layers:
        raise ValueError("No MoE layers found in baseline checkpoint")
    n_experts_per_layer = [int(layer_n_experts(layer)) for layer in moe_layers]
    first_gate = getattr(moe_layers[0], "gate", None)
    if first_gate is None or not hasattr(first_gate, "weight"):
        raise TypeError("This analysis expects the original fixed-Top-K baseline checkpoint")
    top_k = int(getattr(first_gate, "top_k", 6))
    if top_r_values is None:
        top_r_values = list(range(1, top_k + 1))
    top_r_values = sorted({int(r) for r in top_r_values})
    if not top_r_values or top_r_values[-1] != top_k:
        raise ValueError(f"top_r_values must end at top_k={top_k}, got {top_r_values}")

    all_summary_rows: List[Dict[str, Any]] = []
    all_marginal_rows: List[Dict[str, Any]] = []

    sources = []
    if slimpajama_dataset is not None:
        sources.append(("SlimPajama", slimpajama_dataset))
    if minipile_dataset is not None:
        sources.append(("MiniPile", minipile_dataset))

    for source_name, dataset in sources:
        print(f"\n[analysis] ===== {source_name} ({len(dataset):,} sequences) =====")
        source_rows: List[Dict[str, Any]] = []
        overall_counts = [
            np.zeros(int(e), dtype=np.float64) for e in n_experts_per_layer
        ]
        for domain_name, subset in _domain_groups(dataset):
            print(f"[analysis] {source_name} / {domain_name}: {len(subset):,} sequences")
            row, counts = _analyze_domain(
                model=model,
                tokenizer=tokenizer,
                subset=subset,
                domain_name=domain_name,
                source_name=source_name,
                top_r_values=top_r_values,
                top_k=top_k,
                n_experts_per_layer=n_experts_per_layer,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                tolerance=tolerance,
                renormalize=renormalize,
                device=device_t,
                max_batches=max_batches_per_domain,
            )
            source_rows.append(row)
            for i, c in enumerate(counts):
                overall_counts[i] += c
            print(
                "  "
                + _format_table(
                    [row],
                    [
                        ("domain", "domain", "{}"),
                        ("seqs", "sequences", "{}"),
                        ("k*", "mean_k_star", "{:.2f}"),
                        ("ExcessRatio", "excess_assignment_ratio", "{:.3f}"),
                        ("ActiveMaxVio", "active_max_vio", "{:.4f}"),
                        ("avgK", "avg_active_k", "{:.2f}"),
                    ],
                ).splitlines()[-1]
            )
        overall_row = _overall_row(source_name, source_rows, overall_counts, top_k)
        source_rows.append(overall_row)
        all_summary_rows.extend(source_rows)
        print("[analysis] Overall:")
        print(
            _format_table(
                [overall_row],
                [
                    ("source", "source", "{}"),
                    ("seqs", "sequences", "{}"),
                    ("tokens", "target_tokens", "{}"),
                    ("k*", "mean_k_star", "{:.2f}"),
                    ("ExcessRatio", "excess_assignment_ratio", "{:.3f}"),
                    ("ActiveMaxVio", "active_max_vio", "{:.4f}"),
                    ("avgK", "avg_active_k", "{:.2f}"),
                ],
            )
        )

        if include_marginal:
            pairs, shares = _select_marginal_pairs(
                overall_counts, marginal_top_experts
            )
            if pairs:
                print(
                    f"[analysis] Marginal Loss Utility on {source_name} "
                    f"({len(pairs)} top experts, subset <= {marginal_max_samples} rows)"
                )
                marginal_rows = marginal_loss_utility(
                    model=model,
                    dataset=dataset,
                    tokenizer=tokenizer,
                    pairs=pairs,
                    usage_shares=shares,
                    max_samples=marginal_max_samples,
                    batch_size=batch_size,
                    max_seq_len=max_seq_len,
                    seed=seed,
                    device=device_t,
                )
                for row in marginal_rows:
                    row["source"] = source_name
                all_marginal_rows.extend(marginal_rows)
                print(
                    _format_table(
                        marginal_rows,
                        [
                            ("layer", "layer_idx", "{}"),
                            ("expert", "expert_id", "{}"),
                            ("usage_share", "usage_share", "{:.4f}"),
                            ("base_NLL", "base_nll_routed", "{:.4f}"),
                            ("DeltaNLL", "marginal_delta_nll", "{:.6f}"),
                            ("tokens", "num_routed_tokens", "{}"),
                        ],
                    )
                )

    result = {
        "model_path": str(model_path),
        "settings": {
            "batch_size": int(batch_size),
            "max_seq_len": int(max_seq_len),
            "tolerance": float(tolerance),
            "renormalize": bool(renormalize),
            "top_k": top_k,
            "top_r_values": list(top_r_values),
            "marginal_top_experts": int(marginal_top_experts),
            "marginal_max_samples": int(marginal_max_samples),
            "max_batches_per_domain": max_batches_per_domain,
            "seed": int(seed),
        },
        "n_moe_layers": len(moe_layers),
        "n_experts_per_layer": n_experts_per_layer,
        "summary": all_summary_rows,
        "marginal_loss_utility": all_marginal_rows,
    }
    if save_json:
        _write_json(result, save_json)
    return result


def _write_json(payload: Dict[str, Any], path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"[analysis] Saved results to {path}")


def run_baseline_assumption_suite(
    checkpoints: Dict[str, str],
    slimpajama_dataset=None,
    minipile_dataset=None,
    batch_size: int = 8,
    max_seq_len: int = 512,
    tolerance: float = 0.01,
    renormalize: bool = True,
    top_r_values: Optional[Sequence[int]] = None,
    marginal_top_experts: int = 5,
    marginal_max_samples: int = 512,
    include_marginal: bool = True,
    max_batches_per_domain: Optional[int] = None,
    seed: int = 44,
    device: Optional[Any] = None,
    save_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the assumption analysis for one or more named checkpoints.

    Missing checkpoint paths are skipped with a warning, so the same notebook
    works before and after fine-tuning.  Returned rows carry ``model_stage``.
    """
    if slimpajama_dataset is None and minipile_dataset is None:
        raise ValueError("Provide at least one prepared analysis dataset")

    summary_rows: List[Dict[str, Any]] = []
    marginal_rows: List[Dict[str, Any]] = []
    by_stage: Dict[str, Any] = {}
    settings: Optional[Dict[str, Any]] = None

    for stage_label, checkpoint in checkpoints.items():
        if not checkpoint or not os.path.isdir(str(checkpoint)):
            print(f"[skip] {stage_label}: checkpoint not found: {checkpoint}")
            continue
        print(f"\n########## {stage_label}: {checkpoint} ##########")
        result = run_baseline_assumption_analysis(
            model_path=str(checkpoint),
            slimpajama_dataset=slimpajama_dataset,
            minipile_dataset=minipile_dataset,
            device=device,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            tolerance=tolerance,
            renormalize=renormalize,
            top_r_values=top_r_values,
            marginal_top_experts=marginal_top_experts,
            marginal_max_samples=marginal_max_samples,
            include_marginal=include_marginal,
            max_batches_per_domain=max_batches_per_domain,
            seed=seed,
            save_json=None,
        )
        settings = result.get("settings", settings)
        by_stage[stage_label] = result
        for row in result["summary"]:
            row["model_stage"] = stage_label
            summary_rows.append(row)
        for row in result["marginal_loss_utility"]:
            row["model_stage"] = stage_label
            marginal_rows.append(row)

    combined = {
        "checkpoints": {k: str(v) for k, v in checkpoints.items()},
        "settings": settings or {},
        "summary": summary_rows,
        "marginal_loss_utility": marginal_rows,
        "by_stage": by_stage,
    }
    if save_json:
        _write_json(combined, save_json)
    return combined


def print_baseline_assumption_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """Print/display the Over-Activation/MaxVio and Marginal Utility tables."""
    import pandas as pd

    try:
        from IPython.display import display
    except Exception:
        display = None

    summary_cols = [
        "model_stage", "source", "domain", "sequences", "input_tokens",
        "target_tokens", "mean_k_star", "excess_assignment_ratio",
        "active_max_vio", "avg_active_k",
    ]
    marginal_cols = [
        "model_stage", "source", "layer_idx", "expert_id", "usage_share",
        "base_nll_routed", "marginal_delta_nll", "num_routed_tokens",
    ]
    summary_df = pd.DataFrame(
        result.get("summary") or [], columns=summary_cols
    )
    if list(summary_df.columns) != summary_cols and len(summary_df):
        summary_df = summary_df.reindex(columns=summary_cols)
    marginal_df = pd.DataFrame(
        result.get("marginal_loss_utility") or [], columns=marginal_cols
    )
    if list(marginal_df.columns) != marginal_cols and len(marginal_df):
        marginal_df = marginal_df.reindex(columns=marginal_cols)

    print("\n=== Over-Activation (Excess Assignment Ratio) + Active MaxVio ===")
    if len(summary_df):
        if display is not None:
            display(summary_df)
        else:
            print(summary_df.to_string(index=False))
    else:
        print("No summary rows (check checkpoint paths / datasets).")

    print("\n=== Redundant Expert Use (Marginal Loss Utility Delta NLL) ===")
    if len(marginal_df):
        if display is not None:
            display(marginal_df)
        else:
            print(marginal_df.to_string(index=False))
    else:
        print("No marginal utility rows.")

    print("\n=== Headline numbers (same held-out data before/after fine-tuning) ===")
    top_k = int((result.get("settings") or {}).get("top_k", 6))
    for row in result.get("summary") or []:
        if str(row.get("domain", "")).startswith("ALL"):
            print(
                f"{row.get('model_stage')} | {row.get('source')}: "
                f"E[k*]={row.get('mean_k_star', float('nan')):.3f} / {top_k}, "
                f"Excess Assignment Ratio={100.0 * row.get('excess_assignment_ratio', float('nan')):.2f}%, "
                f"Active MaxVio={row.get('active_max_vio', float('nan')):.4f}, "
                f"avg active k={row.get('avg_active_k', float('nan')):.2f}"
            )
    return {"summary_df": summary_df, "marginal_df": marginal_df}


__all__ = [
    "run_baseline_assumption_analysis",
    "run_baseline_assumption_suite",
    "print_baseline_assumption_summary",
]
