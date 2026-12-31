"""DYNMoE gate contract, load-loss, and grouped expert dispatch.

These helpers are used by the DYNMoE Top-Any model: the strict
:class:`GateOutput` contract, the shared all-expert load-loss formula, and the
token-permutation grouped expert dispatch.  The unmodified original
DeepSeekMoE baseline keeps its own fixed-Top-K gate/MoE implementation and is
bridged by external monitoring/evaluation adapters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..precision_utils import all_reduce_sum_tensor


@dataclass
class GateOutput:
    """Strict router output shared by model, monitoring and evaluation.

    Shapes are for ``T = batch * seq_len`` tokens:
        indices          [T, K] long, -1 for inactive/padded slots
        weights          [T, K] float, 0 for inactive/padded slots
        hard_mask        [T, E] float, forward hard mask with STE gradients
        valid_token_mask [T] bool
        probs            [T, E] differentiable all-expert probabilities
        aux_loss         scalar tensor (training only) or None
    """

    indices: torch.Tensor
    weights: torch.Tensor
    hard_mask: torch.Tensor
    valid_token_mask: torch.Tensor
    probs: torch.Tensor
    aux_loss: Optional[torch.Tensor] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "indices": self.indices,
            "weights": self.weights,
            "hard_mask": self.hard_mask,
            "valid_token_mask": self.valid_token_mask,
            "probs": self.probs,
            "aux_loss": self.aux_loss,
        }


def compute_load_loss(
    probs: torch.Tensor,
    hard: torch.Tensor,
    valid: torch.Tensor,
    seq_aux: bool,
) -> torch.Tensor:
    """Return ``L_load = E_l * sum_i f_i * P_i`` (differentiable through P).

    ``probs`` and ``hard`` have shape ``[B, S, E_l]``; ``valid`` is ``[B, S]``.
    Counts ``f_i`` are detached and computed over all surviving experts; the
    probability mean ``P_i`` is differentiable and never renormalised over a
    token's selected subset.  For ``seq_aux=True`` the counts are per sequence
    by construction (each sequence has its own routing set), then averaged over
    sequences with valid tokens.  For ``seq_aux=False`` assignment counts are
    all-reduced across ranks before forming ``f_i``.
    """
    e_l = probs.shape[-1]
    valid_f = valid.to(dtype=probs.dtype)
    probs_f = probs.float()
    hard_f = hard.float().detach()
    zero = probs_f.sum() * 0.0

    if seq_aux:
        counts = (hard_f * valid_f.unsqueeze(-1)).sum(dim=1).detach()
        k_total = counts.sum(dim=-1, keepdim=True)
        fractions = counts / k_total.clamp_min(1.0)
        valid_counts = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        p_mean_seq = (probs_f * valid_f.unsqueeze(-1)).sum(dim=1) / valid_counts
        seq_losses = e_l * (fractions * p_mean_seq).sum(dim=-1)
        has_sequences = (valid_f.sum(dim=-1) > 0.0).to(probs_f.dtype)
        return (seq_losses * has_sequences).sum() / has_sequences.sum().clamp_min(1.0)

    local_counts = hard_f.reshape(-1, e_l).sum(dim=0)
    counts = all_reduce_sum_tensor(local_counts).detach()
    k_total = counts.sum()
    safe_total = k_total.clamp_min(1.0)
    fractions = torch.where(k_total > 0.0, counts / safe_total, torch.zeros_like(counts))
    valid_flat = valid.reshape(-1)
    valid_f_flat = valid_f.reshape(-1)
    p_flat = probs_f.reshape(-1, e_l)
    p_mean = (
        (p_flat * valid_f_flat.unsqueeze(-1)).sum(dim=0)
        / valid_f_flat.sum().clamp_min(1.0)
    )
    loss = e_l * torch.sum(fractions * p_mean)
    return torch.where(k_total > 0.0, loss, zero)


def grouped_expert_forward(
    experts: nn.ModuleList,
    sorted_tokens: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Run all routed experts on token-permuted assignments.

    Uses ``F.grouped_mm`` / ``torch._grouped_mm`` when the runtime exposes a
    grouped kernel for CUDA FP16/BF16 tensors.  Empty groups are valid because
    ``offsets`` is non-decreasing and may contain repeated cumulative counts.
    On CPU/older PyTorch builds, or if the experimental kernel rejects a shape,
    the same permutation is consumed group-by-group with ordinary expert modules.
    Offsets always describe the surviving contiguous expert IDs ``0..E_l-1``.
    """
    if sorted_tokens.shape[0] == 0:
        return sorted_tokens.new_zeros((0, sorted_tokens.shape[1]))

    grouped_mm = getattr(F, "grouped_mm", None)
    if grouped_mm is None:
        grouped_mm = getattr(torch, "_grouped_mm", None)
    native = (
        sorted_tokens.is_cuda
        and sorted_tokens.dtype in (torch.float16, torch.bfloat16)
        and grouped_mm is not None
        and len(experts) > 0
    )
    if native:
        try:
            native = torch.cuda.get_device_capability(sorted_tokens.device)[0] >= 8
        except Exception:
            native = False
    if native:
        try:
            # For a jagged 2-D activation and 3-D expert weights, grouped_mm
            # expects mat_b in (G, N, K) layout with cumulative row ends in
            # ``offs``.  nn.Linear already owns weights in (N, K), so no
            # transpose is applied.  Empty experts are represented by equal
            # consecutive offsets.
            gate_w = torch.stack([expert.gate_proj.weight for expert in experts], dim=0)
            up_w = torch.stack([expert.up_proj.weight for expert in experts], dim=0)
            down_w = torch.stack([expert.down_proj.weight for expert in experts], dim=0)
            offs = offsets.to(dtype=torch.int32)
            gate_out = grouped_mm(sorted_tokens, gate_w, offs=offs)
            up_out = grouped_mm(sorted_tokens, up_w, offs=offs)
            act_fn = experts[0].act_fn
            hidden = act_fn(gate_out) * up_out
            return grouped_mm(hidden, down_w, offs=offs)
        except Exception:
            # Experimental grouped kernels vary by PyTorch/CUDA build.  Fall
            # through to the exact same permutation with standard expert ops.
            pass

    ends = offsets.detach().cpu().tolist()
    start = 0
    chunks = []
    for expert_idx, end in enumerate(ends):
        end = int(end)
        if end > start:
            chunks.append(experts[expert_idx](sorted_tokens[start:end]))
        start = end
    if not chunks:
        return sorted_tokens.new_zeros((0, experts[0].down_proj.out_features))
    return torch.cat(chunks, dim=0)


__all__ = [
    "GateOutput",
    "compute_load_loss",
    "grouped_expert_forward",
]
