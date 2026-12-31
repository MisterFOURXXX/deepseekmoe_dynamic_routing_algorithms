"""Shared routing metrics, MaxVio and active-parameter accounting.

Monitoring and evaluation import this module so they cannot drift apart.
Everything here uses per-layer ``E_l = len(layer.experts)`` and the single
MaxVio definition from the revised approach:

    K_l       = sum_i c_{l,i}
    MaxVio_l  = max_i |c_{l,i} - K_l / E_l| / K_l

The reported value is the mean over MoE layers; counts are never pooled across
layers before taking the maximum.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def unwrap_model(model: Any) -> Any:
    return model.module if hasattr(model, "module") else model


def get_moe_layers(model: Any) -> List[torch.nn.Module]:
    """Return MoE FFN modules in decoder-layer order."""
    model = unwrap_model(model)
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        layers = getattr(model, "layers", None)
    if layers is None:
        return []

    moe_layers: List[torch.nn.Module] = []
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        if hasattr(mlp, "experts") and hasattr(mlp, "gate"):
            moe_layers.append(mlp)
    return moe_layers


def layer_n_experts(layer: torch.nn.Module) -> int:
    experts = getattr(layer, "experts", None)
    if experts is not None:
        return len(experts)
    gate = getattr(layer, "gate", None)
    return int(getattr(gate, "num_experts", getattr(gate, "n_routed_experts", 0)) or 0)


def layer_gate(layer: torch.nn.Module) -> Any:
    return getattr(layer, "gate", None)


def experts_per_layer(model: Any) -> List[int]:
    return [layer_n_experts(layer) for layer in get_moe_layers(model)]


def _valid_mask_for(
    valid_token_mask: Any, n_tokens: int, device: torch.device
) -> Optional[torch.Tensor]:
    """Flatten an attention/valid mask to ``[n_tokens]`` on ``device``."""
    if valid_token_mask is None or not torch.is_tensor(valid_token_mask):
        return None
    try:
        mask = valid_token_mask.detach().to(device=device).bool().reshape(-1)
    except Exception:
        return None
    if mask.numel() == n_tokens:
        return mask
    if mask.numel() > n_tokens:
        # e.g. attention mask covers cached tokens + current tokens; keep the
        # current token positions.
        return mask[-n_tokens:]
    return None


def _count_indices(
    idx: torch.Tensor,
    n_experts: int,
    valid_token_mask: Any = None,
    base_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if idx.dim() == 1:
        idx = idx.unsqueeze(-1)
    if idx.dim() == 3:
        idx = idx.reshape(-1, idx.shape[-1])
    n_tokens = idx.shape[0]
    device = idx.device
    extra_valid = _valid_mask_for(valid_token_mask, n_tokens, device)
    if base_valid is not None:
        base_valid = base_valid.reshape(-1).bool().to(device)
        if base_valid.numel() != n_tokens:
            base_valid = _valid_mask_for(base_valid, n_tokens, device)
    if base_valid is None and extra_valid is None:
        valid = (idx >= 0).any(dim=-1)
    else:
        valid = torch.ones(n_tokens, dtype=torch.bool, device=device)
        if base_valid is not None:
            valid = valid & base_valid
        if extra_valid is not None:
            valid = valid & extra_valid
    idx = idx.long().masked_fill(~valid.unsqueeze(-1), -1)
    flat_idx = idx.reshape(-1)
    keep = flat_idx >= 0
    flat_idx = flat_idx[keep]
    if flat_idx.numel() > 0:
        counts = torch.bincount(flat_idx, minlength=int(n_experts)).to(torch.float32)
    else:
        counts = torch.zeros(int(n_experts), dtype=torch.float32, device=device)
    if counts.numel() < int(n_experts):
        counts = F.pad(counts, (0, int(n_experts) - counts.numel()))
    return counts[: int(n_experts)], valid


def _count_hard_mask(
    hard_mask: torch.Tensor,
    valid_token_mask: Any = None,
    base_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    hard = hard_mask.detach()
    if hard.dim() == 3:
        hard = hard.reshape(-1, hard.shape[-1])
    if hard.dtype != torch.float32:
        hard = hard.float()
    n_tokens = hard.shape[0]
    device = hard.device
    extra_valid = _valid_mask_for(valid_token_mask, n_tokens, device)
    if base_valid is not None:
        base_valid = base_valid.reshape(-1).bool().to(device)
        if base_valid.numel() != n_tokens:
            base_valid = _valid_mask_for(base_valid, n_tokens, device)
    if base_valid is None and extra_valid is None:
        valid = hard.sum(dim=-1) > 0
    else:
        valid = torch.ones(n_tokens, dtype=torch.bool, device=device)
        if base_valid is not None:
            valid = valid & base_valid
        if extra_valid is not None:
            valid = valid & extra_valid
    hard = hard * valid.to(dtype=hard.dtype).unsqueeze(-1)
    return hard.sum(dim=0), valid


def counts_from_gate_output(
    output: Any,
    n_experts: int,
    valid_token_mask: Any = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract hard routed-assignment counts from either gate interface.

    Supports the DYNMoE ``GateOutput`` contract (hard_mask/indices/valid mask)
    and the **original baseline** ``MoEGate`` tuple
    ``(topk_idx, topk_weight, aux_loss)``.  ``valid_token_mask`` optionally
    supplies the batch attention mask so padding tokens are excluded for the
    original baseline gate as well (the original gate has no mask argument).
    It never infers active experts from probability values.  Returns
    ``(counts[E] float, valid_mask[T] bool)`` on the output's device.
    """
    # Dataclass / dict contract.
    hard_mask = _field(output, "hard_mask")
    indices = _field(output, "indices")
    valid = _field(output, "valid_token_mask")

    if hard_mask is not None:
        return _count_hard_mask(hard_mask, valid, base_valid=valid_token_mask)
    if indices is not None:
        return _count_indices(indices, n_experts, valid, base_valid=valid_token_mask)

    # Original DeepSeekMoE MoEGate: (topk_idx, topk_weight, aux_loss), where
    # the first element is integer expert indices.
    if isinstance(output, (tuple, list)) and output:
        first = output[0]
        if torch.is_tensor(first):
            if first.is_floating_point():
                # Defensive legacy dense-weight fallback; never used by the
                # baseline (its first element is topk_idx).
                hard = (first.detach() > 0.5).float()
                return _count_hard_mask(hard, valid, base_valid=valid_token_mask)
            return _count_indices(first.detach(), n_experts, valid, base_valid=valid_token_mask)

    raise TypeError(
        "Gate output does not expose hard_mask/indices/valid_token_mask; "
        f"got {type(output)!r}"
    )


def max_vio_from_counts(counts: Any) -> float:
    """Unified per-layer MaxVio for one layer's assignment counts."""
    arr = np.asarray(counts, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    expected = total / float(arr.size)
    return float(np.max(np.abs(arr - expected)) / total)


def max_vio_tensor(counts: torch.Tensor) -> torch.Tensor:
    """GPU-friendly unified MaxVio for one layer (no CPU sync)."""
    c = counts.detach().to(torch.float64)
    if c.numel() == 0:
        return torch.zeros((), device=c.device, dtype=torch.float64)
    total = c.sum()
    expected = total / float(c.numel())
    value = torch.max(torch.abs(c - expected)) / total.clamp_min(1e-30)
    return torch.where(total > 0.0, value, torch.zeros_like(value))


def mean_max_vio(counts_per_layer: Sequence[Any]) -> float:
    """Mean of per-layer MaxVio values; layers with zero counts are skipped."""
    values = []
    for counts in counts_per_layer:
        arr = np.asarray(counts, dtype=np.float64).ravel()
        if arr.size and float(arr.sum()) > 0.0:
            values.append(max_vio_from_counts(arr))
    return float(np.mean(values)) if values else 0.0


def per_layer_max_vio(counts_per_layer: Sequence[Any]) -> List[float]:
    out = []
    for counts in counts_per_layer:
        arr = np.asarray(counts, dtype=np.float64).ravel()
        out.append(max_vio_from_counts(arr) if arr.size and float(arr.sum()) > 0 else 0.0)
    return out


def expert_param_counts(layer: torch.nn.Module) -> List[int]:
    """Exact parameter count of every surviving routed expert (all matrices/biases)."""
    return [int(sum(p.numel() for p in expert.parameters())) for expert in layer.experts]


def active_parameter_summary(
    model: Any,
    avg_k_per_layer: Optional[Sequence[float]] = None,
    counts_per_layer: Optional[Sequence[Any]] = None,
    allow_uniform_fallback: bool = False,
) -> Dict[str, Any]:
    """Compute total and active parameters per token using actual expert shapes.

    ``active = non_routed + sum_l avg_k_l * sum_i f_{l,i} * P_{l,i}``

    where ``P_{l,i}`` is the actual parameter count of expert ``i`` in layer
    ``l`` and ``f_{l,i}`` is its routed-assignment fraction from per-layer
    routing counts.  This includes all three SwiGLU matrices and any expert
    bias parameters.  Real monitoring/evaluation callers always pass exact
    per-layer counts; omitting counts or passing zero-total counts raises by
    default so a misleading uniform estimate is never produced silently.
    ``allow_uniform_fallback=True`` is available only for explicit offline
    estimates and still marks each layer via ``fraction_source``.
    """
    model = unwrap_model(model)
    moe_layers = get_moe_layers(model)
    total_params = int(sum(p.numel() for p in model.parameters()))

    per_layer_params = [expert_param_counts(layer) for layer in moe_layers]
    routed_total = int(sum(sum(p) for p in per_layer_params))
    non_routed = int(total_params - routed_total)

    if avg_k_per_layer is None:
        avg_k_per_layer = [float("nan")] * len(moe_layers)
    avg_k_per_layer = list(avg_k_per_layer)
    if len(avg_k_per_layer) < len(moe_layers):
        raise ValueError(
            "avg_k_per_layer must provide one value per MoE layer; "
            f"got {len(avg_k_per_layer)} for {len(moe_layers)} layers"
        )
    counts_available = counts_per_layer is not None and len(counts_per_layer) > 0
    if not counts_available and not allow_uniform_fallback:
        raise ValueError(
            "active_parameter_summary requires per-layer routing counts; "
            "pass counts_per_layer from monitoring/evaluation or explicitly "
            "set allow_uniform_fallback=True for a flagged offline estimate"
        )
    if counts_available and len(counts_per_layer) < len(moe_layers):
        raise ValueError(
            "counts_per_layer must provide one count vector per MoE layer; "
            f"got {len(counts_per_layer)} for {len(moe_layers)} layers"
        )

    layer_active = []
    layer_meta = []
    fraction_sources = []
    active_routed = 0.0

    for idx, layer in enumerate(moe_layers):
        params_i = per_layer_params[idx]
        e_l = len(params_i)
        if e_l == 0:
            layer_active.append(0.0)
            layer_meta.append({"E_l": 0, "avg_k_l": 0.0, "params": []})
            fraction_sources.append("empty")
            continue

        fractions = None
        if counts_available:
            raw_counts = counts_per_layer[idx]
            if torch.is_tensor(raw_counts):
                raw_counts = raw_counts.detach().cpu().numpy()
            c = np.asarray(raw_counts, dtype=np.float64).ravel()
            if c.size != e_l:
                raise ValueError(
                    f"Routing counts for MoE layer {idx} have {c.size} entries, "
                    f"expected E_l={e_l}"
                )
            total_c = float(c.sum())
            if total_c > 0:
                fractions = c / total_c

        if fractions is None:
            if not allow_uniform_fallback:
                raise ValueError(
                    f"Routing counts for MoE layer {idx} have zero total; "
                    "cannot compute exact active parameters"
                )
            fractions = np.full(e_l, 1.0 / float(e_l), dtype=np.float64)
            fraction_sources.append("uniform_fallback")
        else:
            fraction_sources.append("routing_counts")

        k_l = avg_k_per_layer[idx]
        try:
            k_l = float(k_l)
        except (TypeError, ValueError):
            k_l = float("nan")
        if not np.isfinite(k_l) or k_l < 0:
            raise ValueError(f"Invalid avg_k_l for MoE layer {idx}: {k_l!r}")

        mean_params_per_assignment = float(sum(f * p for f, p in zip(fractions, params_i)))
        layer_cost = k_l * mean_params_per_assignment
        active_routed += layer_cost
        layer_active.append(layer_cost)
        layer_meta.append(
            {
                "E_l": int(e_l),
                "avg_k_l": float(k_l),
                "params": [int(p) for p in params_i],
                "mean_expert_params": mean_params_per_assignment,
            }
        )

    active_params = int(round(non_routed + active_routed))
    return {
        "total_params": total_params,
        "active_params": active_params,
        "non_routed_params": non_routed,
        "routed_params_total": routed_total,
        "active_routed_params_per_token": float(active_routed),
        "fraction_source": fraction_sources,
        "per_layer": layer_meta,
    }


def analytical_forward_flops(
    active_params: int,
    total_tokens: int,
    config: Any,
    seq_len: int,
) -> float:
    """Analytical forward FLOPs (no FlopCounterMode / custom-kernel dependence).

    Linear layers contribute ``2 * active_params`` FLOPs per token.  Attention
    score/value products add ``4 * L * S * H`` per token for sequence length S.
    This is deliberately transparent and uses the exact active parameter count.
    """
    n_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    hidden = int(getattr(config, "hidden_size", 0) or 0)
    per_token = 2.0 * float(active_params or 0) + 4.0 * float(n_layers) * float(seq_len) * float(hidden)
    return float(per_token) * float(total_tokens)


def paper_flops_per_sequence(active_params: int, config: Any, seq_len: int) -> float:
    n_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    hidden = int(getattr(config, "hidden_size", 0) or 0)
    vocab = int(getattr(config, "vocab_size", 0) or 0)
    attention = 4.0 * float(n_layers) * float(hidden) * float(seq_len)
    lm_head = 2.0 * float(vocab) * float(hidden)
    per_token = 6.0 * float(active_params or 0) + attention + lm_head
    return float(per_token) * float(seq_len)


def format_int_list(values: Sequence[int]) -> str:
    return "[" + ", ".join(str(int(v)) for v in values) + "]"


def format_float_list(values: Sequence[float], digits: int = 2) -> str:
    return "[" + ", ".join(f"{float(v):.{digits}f}" for v in values) + "]"
