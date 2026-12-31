"""Core metrics for baseline assumption analysis.

All metrics are computed against the untouched trained baseline checkpoint:

* Excess Assignment Ratio: ``(top_k - E[k*]) / top_k`` from an inference-only
  Top-r (r=1..top_k) counterfactual truncation sweep; per token ``k*`` is the
  smallest r whose shifted cross-entropy is within ``tolerance`` (default 1%)
  of the r=top_k loss.
* Active MaxVio: unified per-layer ``max_i |c_{l,i} - K_l/E_l| / K_l`` averaged
  across MoE layers, with padding excluded via ``attention_mask``.
* Marginal Loss Utility: ``E[Loss_without expert i - Loss_with expert i |
  token routed to (layer, expert i)]`` for the most-used experts, with the
  expert output muted during inference.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import DataCollatorForLanguageModeling

from ..training_utils.routing_metrics import get_moe_layers, mean_max_vio, per_layer_max_vio
from .gate_controls import capture_gate_routing, mute_expert_context


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def shifted_token_nll(
    model, batch: Dict[str, Any], chunk_size: int = 256
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token shifted NLL ``[B, S-1]`` and valid-target mask ``[B, S-1]``.

    Uses the backbone hidden states + LM head in chunks (no full ``[B,S,V]``
    logits).  Token position ``t`` predicts ``labels[:, t+1]``.
    """
    input_ids = batch.get("input_ids")
    attention_mask = batch.get("attention_mask")
    labels = batch.get("labels")
    if labels is None:
        raise ValueError("batch must include labels from the data collator")

    device = next(model.parameters()).device
    input_ids = input_ids.to(device) if torch.is_tensor(input_ids) else None
    attention_mask = attention_mask.to(device) if torch.is_tensor(attention_mask) else None
    labels = labels.to(device)

    backbone = getattr(model, "model", None) or model
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise ValueError("Model has no lm_head for token NLL computation")

    outputs = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    hidden = getattr(outputs, "last_hidden_state", None)
    if hidden is None:
        hidden = outputs[0]
    bsz, seq_len = labels.shape
    loss_len = max(seq_len - 1, 0)
    losses = torch.zeros((bsz, loss_len), dtype=torch.float32, device=device)
    if loss_len <= 0:
        return losses, torch.zeros((bsz, 0), dtype=torch.bool, device=device)

    chunk = max(1, int(chunk_size))
    for row in range(bsz):
        row_hidden = hidden[row]
        row_labels = labels[row]
        for start in range(0, loss_len, chunk):
            end = min(start + chunk, loss_len)
            logits = lm_head(row_hidden[start:end]).float()
            targets = row_labels[start + 1 : end + 1]
            ce = F.cross_entropy(logits, targets, reduction="none", ignore_index=-100)
            losses[row, start:end] = ce.to(losses.dtype)
    valid = labels[:, 1:] != -100
    return losses, valid


def routing_counts_from_indices(
    indices: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    n_experts: int,
) -> torch.Tensor:
    """Per-expert assignment counts for one layer, padding-masked."""
    if indices is None:
        return torch.zeros(int(n_experts), dtype=torch.float64)
    idx = indices.detach()
    if idx.dim() == 1:
        idx = idx.unsqueeze(-1)
    if idx.dim() == 3:
        idx = idx.reshape(-1, idx.shape[-1])
    n_tokens = idx.shape[0]
    device = idx.device
    if attention_mask is not None:
        valid = attention_mask.detach().to(device=device).bool().reshape(-1)
        if valid.numel() != n_tokens:
            if valid.numel() > n_tokens:
                valid = valid[-n_tokens:]
            else:
                valid = torch.ones(n_tokens, dtype=torch.bool, device=device)
    else:
        valid = torch.ones(n_tokens, dtype=torch.bool, device=device)
    idx = idx.long().masked_fill(~valid.unsqueeze(-1), -1).reshape(-1)
    keep = idx >= 0
    flat = idx[keep]
    if flat.numel() == 0:
        return torch.zeros(int(n_experts), dtype=torch.float64, device=device)
    counts = torch.bincount(flat, minlength=int(n_experts)).to(torch.float64)
    if counts.numel() > int(n_experts):
        counts = counts[: int(n_experts)]
    elif counts.numel() < int(n_experts):
        counts = F.pad(counts, (0, int(n_experts) - counts.numel()))
    return counts


def oracle_k_star_per_token(
    losses_by_r: Sequence[torch.Tensor], valid: torch.Tensor, tolerance: float = 0.01
) -> torch.Tensor:
    """Smallest r in ``1..R`` whose per-token loss is within tolerance of R."""
    num_r = len(losses_by_r)
    if num_r == 0:
        raise ValueError("losses_by_r is empty")
    ref = losses_by_r[-1]
    valid = valid.bool()
    kstar = torch.full(ref.shape, float(num_r), dtype=torch.float32, device=ref.device)
    satisfied = ~valid
    threshold = ref * (1.0 + float(tolerance)) + 1e-12
    for r_idx, loss_r in enumerate(losses_by_r[:-1], start=1):
        ok = valid & (loss_r <= threshold)
        newly = ok & ~satisfied
        kstar = torch.where(newly, torch.full_like(kstar, float(r_idx)), kstar)
        satisfied = satisfied | ok
    return kstar


def summarize_max_vio(counts_per_layer: Sequence[Any]) -> Dict[str, Any]:
    per_layer = per_layer_max_vio(counts_per_layer)
    overall = mean_max_vio(counts_per_layer)
    avg_k = []
    for counts in counts_per_layer:
        arr = np.asarray(
            counts.detach().cpu().numpy() if torch.is_tensor(counts) else counts,
            dtype=np.float64,
        ).ravel()
        total = float(arr.sum())
        if total > 0:
            # Counts per layer sum is n_valid_tokens * top_k; saved with counts
            # separately below when a token count is supplied.
            avg_k.append(float(arr.sum()))
        else:
            avg_k.append(0.0)
    return {
        "active_max_vio": float(overall),
        "per_layer_max_vio": [float(v) for v in per_layer],
        "layer_count_sums": [float(v) for v in avg_k],
    }


def _batch_loader(dataset, tokenizer, max_seq_len: int, batch_size: int, seed: int = 44):
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False, pad_to_multiple_of=8
    )
    return DataLoader(
        dataset,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        drop_last=False,
    )


def marginal_loss_utility(
    model,
    dataset,
    tokenizer,
    pairs: Sequence[Tuple[int, int]],
    usage_shares: Optional[Sequence[float]] = None,
    max_samples: int = 512,
    batch_size: int = 8,
    max_seq_len: int = 512,
    seed: int = 44,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    """Compute leave-one-expert-muted ΔNLL for selected (layer, expert) pairs.

    For each pair, tokens in ``dataset`` routed to that expert at that layer
    are identified; the expert output is muted for all tokens and the mean
    token NLL increase on those routed tokens is reported.  A deterministic
    subset of up to ``max_samples`` rows is used when the dataset is larger.
    """
    pairs = [(int(layer_idx), int(expert_id)) for layer_idx, expert_id in pairs]
    if not pairs:
        return []
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    layers = get_moe_layers(model)

    n_total = len(dataset)
    if n_total > int(max_samples):
        rng = np.random.default_rng(int(seed))
        indices = np.sort(rng.choice(n_total, size=int(max_samples), replace=False))
        subset = dataset.select(indices.tolist())
    else:
        subset = dataset
    if hasattr(subset, "column_names"):
        keep = [c for c in ("input_ids", "attention_mask") if c in subset.column_names]
        if keep:
            subset = subset.select_columns(keep)
    loader = _batch_loader(subset, tokenizer, max_seq_len, batch_size, seed)

    # Base pass: per-token losses and masks of tokens routed to each pair.
    base_losses_cpu: List[torch.Tensor] = []
    routed_masks: Dict[Tuple[int, int], List[torch.Tensor]] = {p: [] for p in pairs}
    with torch.no_grad(), capture_gate_routing(model) as capture:
        for batch in loader:
            batch = _move_batch(batch, device)
            capture.clear()
            losses, valid = shifted_token_nll(model, batch)
            base_losses_cpu.append(losses.detach().cpu())
            for layer_idx, expert_id in pairs:
                indices = capture.latest.get(layer_idx)
                if indices is None:
                    routed = torch.zeros_like(valid, dtype=torch.bool)
                else:
                    idx_full = indices.detach().reshape(losses.shape[0], -1, indices.shape[-1])
                    used = (idx_full == expert_id).any(dim=-1)  # [B, S]
                    # loss position t corresponds to input token position t
                    routed = used[:, : losses.shape[1]] & valid
                routed_masks[(layer_idx, expert_id)].append(routed.detach().cpu())

    results: List[Dict[str, Any]] = []
    for pair_idx, (layer_idx, expert_id) in enumerate(pairs):
        layer = layers[layer_idx]
        base_vals: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        for batch_idx, mask in enumerate(routed_masks[(layer_idx, expert_id)]):
            if mask.any():
                base_vals.append(base_losses_cpu[batch_idx][mask])
                masks.append(mask)
            else:
                masks.append(mask)
        if not masks or not any(bool(m.any()) for m in masks):
            results.append(
                {
                    "layer_idx": layer_idx,
                    "expert_id": expert_id,
                    "usage_share": float(usage_shares[pair_idx]) if usage_shares is not None else float("nan"),
                    "base_nll_routed": float("nan"),
                    "marginal_delta_nll": 0.0,
                    "num_routed_tokens": 0,
                    "num_tokens_subset": int(sum(m.numel() for m in masks)),
                }
            )
            continue
        base_concat = torch.cat([v.float() for v in base_vals]) if base_vals else torch.zeros(0)
        delta_sum = 0.0
        token_count = 0
        with torch.no_grad(), mute_expert_context(layer, expert_id):
            for batch_idx, batch in enumerate(loader):
                batch = _move_batch(batch, device)
                losses, _valid = shifted_token_nll(model, batch)
                mask = masks[batch_idx]
                if not bool(mask.any()):
                    continue
                muted_vals = losses.detach().cpu()[mask].float()
                # base_vals list is ordered by batches with any routed tokens;
                # rebuild base per batch from base_losses_cpu instead to keep
                # alignment simple.
                base_vals_b = base_losses_cpu[batch_idx][mask].float()
                delta_sum += float((muted_vals - base_vals_b).sum().item())
                token_count += int(mask.sum().item())
        results.append(
            {
                "layer_idx": layer_idx,
                "expert_id": expert_id,
                "usage_share": float(usage_shares[pair_idx]) if usage_shares is not None else float("nan"),
                "base_nll_routed": float(base_concat.mean().item()) if base_concat.numel() else float("nan"),
                "marginal_delta_nll": float(delta_sum / token_count) if token_count else 0.0,
                "num_routed_tokens": int(token_count),
                "num_tokens_subset": int(sum(m.numel() for m in masks)),
            }
        )
    return results


__all__ = [
    "shifted_token_nll",
    "routing_counts_from_indices",
    "oracle_k_star_per_token",
    "summarize_max_vio",
    "marginal_loss_utility",
]
