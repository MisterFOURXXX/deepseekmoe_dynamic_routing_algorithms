"""DeepSeekMoE with DYNMoE Top-Any routing and hard-pruning support.

Key differences from the original implementation:
* The gate returns a strict ``GateOutput`` contract (indices, weights, hard_mask,
  valid_token_mask, probs).  It never infers active experts from probs > eps.
* Thresholds are calibrated in sigmoid-probability space; both the threshold
  mask and the max_active_k cap use straight-through gradients in training.
* Routing is dropless.  There is no per-expert capacity token dropping.
* ``L_load`` is ``E_l * sum_i f_i * P_i`` over *all* surviving experts, with
  detached counts and differentiable mean probabilities.
* Bias/audit/EMA counters are separate, non-persistent buffers.
* Experts and router tensors can be compacted at a clean stage boundary.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    SequenceClassifierOutputWithPast,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.utils import logging

from .moe_contract import GateOutput, compute_load_loss, grouped_expert_forward
from ..precision_utils import all_reduce_sum_tensor, broadcast_tensor, distributed_info
from .config import DeepseekConfig, MAX_ACTIVE_K, MAX_ROUTED_EXPERTS
from .adaptive_tuning import AdaptiveExpertTuningCallback  # re-exported for compatibility

logger = logging.get_logger(__name__)
_CONFIG_FOR_DOC = "DeepseekConfig"


# ---------------------------------------------------------------------------
# Small cache / RoPE helpers
# ---------------------------------------------------------------------------
def _cache_seq_length(cache: Any, layer_idx: int = 0) -> int:
    if cache is None:
        return 0
    if isinstance(cache, (tuple, list)):
        try:
            layer = cache[layer_idx]
            return int(layer[0].shape[-2])
        except Exception:
            return 0
    getter = getattr(cache, "get_seq_length", None)
    if getter is not None:
        try:
            return int(getter(layer_idx))
        except TypeError:
            try:
                return int(getter())
            except Exception:
                pass
        except Exception:
            pass
    usable = getattr(cache, "get_usable_length", None)
    if usable is not None:
        try:
            return int(usable(0, layer_idx))
        except Exception:
            pass
    seen = getattr(cache, "seen_tokens", None)
    if seen is not None:
        try:
            return int(seen)
        except Exception:
            pass
    return 0


def _get_unpad_data(attention_mask):
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    return indices, cu_seqlens, max_seqlen_in_batch


class DeepseekRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


ALL_LAYERNORM_LAYERS.append(DeepseekRMSNorm)


class DeepseekRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings,
            device=self.inv_freq.device,
            dtype=torch.get_default_dtype(),
        )
        self.max_seq_len_cached = max_position_embeddings

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = int(seq_len)
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq.to(t.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        seq_len = int(seq_len or x.shape[-2])
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )


class DeepseekLinearScalingRotaryEmbedding(DeepseekRotaryEmbedding):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None, scaling_factor=1.0):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = int(seq_len)
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        t = t / self.scaling_factor
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)


class DeepseekDynamicNTKScalingRotaryEmbedding(DeepseekRotaryEmbedding):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None, scaling_factor=1.0):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = int(seq_len)
        if seq_len > self.max_position_embeddings:
            base = self.base * (
                (self.scaling_factor * seq_len / self.max_position_embeddings) - (self.scaling_factor - 1)
            ) ** (self.dim / (self.dim - 2))
            inv_freq = 1.0 / (base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ---------------------------------------------------------------------------
# Feed-forward modules
# ---------------------------------------------------------------------------
class DeepseekMLP(nn.Module):
    def __init__(self, config, hidden_size=None, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DeepseekMoEFFN(nn.Module):
    """SwiGLU expert used for both shared and routed experts."""

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        inter_dim = intermediate_size or config.moe_intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, inter_dim, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# Gate contract and routers (GateOutput / load loss live in moe_contract)
# ---------------------------------------------------------------------------
def _indices_from_mask(mask: torch.Tensor, k: int) -> torch.Tensor:
    """Return [T, k] sorted active expert ids, -1 for unused slots."""
    t, e = mask.shape
    k = max(1, int(k))
    ar = torch.arange(e, device=mask.device).unsqueeze(0).expand(t, e)
    fill = torch.full((t, e), e, dtype=torch.long, device=mask.device)
    masked = torch.where(mask.bool(), ar, fill)
    sorted_idx, _ = torch.sort(masked, dim=-1)
    out = sorted_idx[:, :k]
    return torch.where(out < e, out, torch.full_like(out, -1))


class FusedMoEGate(nn.Module):
    """DYNMoE Top-Any gate with calibrated per-expert thresholds."""

    def __init__(self, config, layer_idx: int = 0, num_experts: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        self.d_model = int(config.hidden_size)
        self.num_experts = int(num_experts if num_experts is not None else config.get_experts_for_layer(layer_idx))
        self.n_routed_experts = self.num_experts
        self.max_k = max(1, min(int(getattr(config, "max_active_k", MAX_ACTIVE_K)), self.num_experts))
        self.min_k = max(1, int(getattr(config, "min_active_k", 1)))
        self.bias_update_rate = float(getattr(config, "router_bias_update_rate", 0.001))
        self.aux_loss_alpha = float(getattr(config, "aux_loss_alpha", 0.01))
        self.seq_aux = bool(getattr(config, "seq_aux", True))
        self.threshold_init = float(getattr(config, "threshold_init", 0.0))
        self.threshold_space = str(getattr(config, "threshold_space", "sigmoid_probability"))

        self.gate_proj = nn.Linear(self.d_model, self.num_experts, bias=False)
        self.thresholds = nn.Parameter(torch.full((self.num_experts,), self.threshold_init))

        # expert_bias is carried with the model; all statistics are transient.
        self.register_buffer("expert_bias", torch.zeros(self.num_experts))
        self.register_buffer("is_active", torch.ones(self.num_experts, dtype=torch.bool), persistent=False)
        self.register_buffer("bias_counts", torch.zeros(self.num_experts), persistent=False)
        self.register_buffer("audit_counts", torch.zeros(self.num_experts), persistent=False)
        self.register_buffer("usage_ema", torch.full((self.num_experts,), 1.0 / self.num_experts), persistent=False)
        self.register_buffer("audit_low_streak", torch.zeros(self.num_experts, dtype=torch.long), persistent=False)

        self.last_gate_output: Optional[GateOutput] = None
        self._pending_aux_loss: Optional[torch.Tensor] = None

    # -- calibration helpers ------------------------------------------------
    @property
    def threshold_probabilities(self) -> torch.Tensor:
        """Thresholds in sigmoid-probability space (the comparison domain)."""
        return torch.sigmoid(self.thresholds)

    def logits_and_probs(self, x_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Must stay differentiable: L_load uses P_i and the STE path uses
        # ``probs``/``soft`` for router gradients (calibration wraps its own
        # calls in torch.no_grad()).
        logits = self.gate_proj(x_flat) + self.expert_bias
        if logits.dtype in (torch.float16, torch.bfloat16):
            probs = torch.sigmoid(logits.float()).to(logits.dtype)
        else:
            probs = torch.sigmoid(logits)
        return logits, probs

    # -- load loss ----------------------------------------------------------
    def _load_loss_from_probs(
        self,
        probs: torch.Tensor,
        hard: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        return compute_load_loss(probs, hard, valid, self.seq_aux)

    # -- forward ------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        valid_token_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> GateOutput:
        if x.dim() == 2:
            bsz, seq_len, d_model = 1, x.shape[0], x.shape[1]
            x_3d = x.unsqueeze(0)
        else:
            bsz, seq_len, d_model = x.shape
            x_3d = x

        if valid_token_mask is None and attention_mask is not None:
            valid_token_mask = attention_mask
        if valid_token_mask is None:
            valid = torch.ones((bsz, seq_len), dtype=torch.bool, device=x.device)
        else:
            valid = valid_token_mask.to(device=x.device).bool().reshape(bsz, seq_len)
        valid_flat = valid.reshape(-1)

        x_flat = x_3d.reshape(-1, d_model)
        logits, probs = self.logits_and_probs(x_flat)
        thresh = torch.sigmoid(self.thresholds.to(probs.dtype))[None, :]

        soft = probs - thresh                       # [T, E]
        hard_raw = (soft > 0.0) & valid_flat[:, None]

        e_l = self.num_experts
        # max_active_k cap.  This is a per-token cap only; routing remains
        # dropless (there is no per-expert capacity / token dropping).
        masked_probs = probs.masked_fill(~valid_flat[:, None], -1.0)
        raw_counts = hard_raw.sum(dim=-1)
        over = raw_counts > self.max_k
        top_idx = torch.topk(masked_probs, k=self.max_k, dim=-1).indices
        cap_mask = torch.zeros_like(hard_raw)
        cap_mask.scatter_(1, top_idx, True)
        cap_mask = cap_mask & valid_flat[:, None]
        hard = torch.where(over[:, None], cap_mask, hard_raw)

        # Zero-activation fallback.  Forward selection is deterministic Top-1
        # for both modes; in training the STE below routes gradients through
        # the selected probability, so training never leaves a token without a
        # differentiable expert path.
        top1 = masked_probs.argmax(dim=-1)
        fb_mask = torch.zeros_like(hard_raw)
        fb_mask.scatter_(1, top1[:, None], True)
        fb_mask = fb_mask & valid_flat[:, None]
        none_active = (hard.sum(dim=-1) == 0) & valid_flat
        hard = torch.where(none_active[:, None], fb_mask, hard)

        hard_f = hard.to(probs.dtype)

        if self.training:
            # STE through BOTH the threshold mask and the max_active_k cap:
            #   threshold rows: all experts above threshold carry soft signal;
            #   capped rows: only the kept cap_mask experts carry soft signal;
            #   fallback rows: only the Top-1 expert carries soft signal.
            # Padding rows are multiplied by zero so no gradient is sent to the
            # gate or experts for padded tokens.  No selected gate weight is
            # detached on this path.
            valid_soft = valid_flat.to(soft.dtype)[:, None]
            soft_valid = soft * valid_soft
            soft_for_mask = torch.where(
                over[:, None], soft_valid * cap_mask.to(soft.dtype), soft_valid
            )
            soft_for_mask = torch.where(
                none_active[:, None], soft_valid * fb_mask.to(soft.dtype), soft_for_mask
            )
            ste_mask = hard_f + (soft_for_mask - soft_for_mask.detach())
        else:
            ste_mask = hard_f

        # Normalised dispatch weights over selected experts only.  L_load uses
        # the unnormalised probabilities above, never these weights.
        # Rows without any selected expert (all-padding rows) get a finite
        # uniform softmax first and are then zeroed explicitly, so the result
        # and its gradients are finite everywhere.
        neg_inf = torch.finfo(logits.dtype).min
        any_selected = hard.any(dim=-1, keepdim=True)
        safe_hard = hard | ~any_selected
        masked_logits = logits.masked_fill(~safe_hard, neg_inf)
        softmax_w = F.softmax(masked_logits, dim=-1)
        softmax_w = softmax_w * safe_hard.to(softmax_w.dtype)
        dense_weights = softmax_w * ste_mask
        dense_weights = dense_weights.masked_fill(~valid_flat[:, None], 0.0)

        indices = _indices_from_mask(hard, self.max_k)
        weights = dense_weights.gather(1, indices.clamp(min=0))
        weights = weights.masked_fill(indices < 0, 0.0)

        # Statistics for bias updates / audits / L_load.  Counts are derived
        # from the hard mask, never from probabilities.
        aux_loss = None
        if self.training:
            local_counts = hard_f.detach().sum(dim=0)
            # bias_counts receives the all-reduced count, so every rank performs
            # the same loss-free bias update.
            global_counts = all_reduce_sum_tensor(local_counts)
            self.bias_counts.add_(global_counts.detach())
            # audit_counts stays rank-local and is all-reduced by the callback.
            self.audit_counts.add_(local_counts.detach())

            probs_3d = probs.reshape(bsz, seq_len, e_l)
            hard_3d = hard.reshape(bsz, seq_len, e_l)
            load_loss = self._load_loss_from_probs(probs_3d, hard_3d, valid)
            aux_loss = self.aux_loss_alpha * load_loss
            self._pending_aux_loss = aux_loss

        out = GateOutput(
            indices=indices,
            weights=weights,
            hard_mask=ste_mask,
            valid_token_mask=valid_flat,
            probs=probs,
            aux_loss=aux_loss,
        )
        self.last_gate_output = out
        return out

    def pop_aux_loss(self) -> Optional[torch.Tensor]:
        loss = self._pending_aux_loss
        self._pending_aux_loss = None
        return loss

    @torch.no_grad()
    def update_loss_free_bias(self) -> None:
        """Loss-free update from all-reduced counts: target K_l / E_l.

        Uses tensor ops only (no ``float(total)`` host sync) and keeps every
        rank on the identical update because ``bias_counts`` was all-reduced.
        """
        counts = self.bias_counts.float()
        total = counts.sum()
        safe_total = total.clamp_min(1.0)
        target = safe_total / float(self.num_experts)
        diff = counts - target
        has_counts = (total > 0.0).to(diff.dtype)
        self.expert_bias.sub_(
            self.bias_update_rate * torch.sign(diff) * has_counts
        )
        self.bias_counts.zero_()

    @torch.no_grad()
    def compact(self, keep_indices: Sequence[int]) -> None:
        """Physically slice experts' router tensors to ``keep_indices``."""
        keep = [int(i) for i in keep_indices]
        if not keep:
            raise ValueError("Cannot compact a gate to zero experts")
        device = self.gate_proj.weight.device
        dtype = self.gate_proj.weight.dtype
        idx = torch.tensor(keep, dtype=torch.long, device=device)
        old = self.gate_proj
        new_weight = old.weight.detach().index_select(0, idx).clone()
        new_proj = nn.Linear(self.d_model, len(keep), bias=old.bias is not None, device=device, dtype=dtype)
        with torch.no_grad():
            new_proj.weight.copy_(new_weight)
            if old.bias is not None:
                new_proj.bias.copy_(old.bias.detach().index_select(0, idx))
        self.gate_proj = new_proj

        self.thresholds = nn.Parameter(
            self.thresholds.detach().index_select(0, idx).clone(),
            requires_grad=self.thresholds.requires_grad,
        )
        self.expert_bias = self.expert_bias.detach().index_select(0, idx).clone()
        self.num_experts = len(keep)
        self.n_routed_experts = len(keep)
        self.max_k = max(1, min(int(self.max_k), self.num_experts))
        self.min_k = max(1, min(int(self.min_k), self.num_experts))

        # Slice long-horizon statistics for surviving experts so the next
        # stage's pruning decisions inherit each survivor's relative usage
        # and hysteresis streak.  Transient per-stage windows (bias/audit
        # counts) reset to zero because a new window starts at the boundary.
        self.register_buffer("is_active", torch.ones(self.num_experts, dtype=torch.bool), persistent=False)
        self.register_buffer("bias_counts", torch.zeros(self.num_experts), persistent=False)
        self.register_buffer("audit_counts", torch.zeros(self.num_experts), persistent=False)
        self.register_buffer(
            "usage_ema",
            self.usage_ema.detach().to(dtype=torch.float64, device=idx.device)
            .index_select(0, idx).clone(),
            persistent=False,
        )
        self.register_buffer(
            "audit_low_streak",
            self.audit_low_streak.detach().to(device=idx.device)
            .index_select(0, idx).clone(),
            persistent=False,
        )
        self._pending_aux_loss = None
        self.last_gate_output = None


class TopKGate(nn.Module):
    """Baseline differentiable Top-K router with the same output contract."""

    def __init__(self, config, layer_idx: int = 0, num_experts: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        self.d_model = int(config.hidden_size)
        self.num_experts = int(num_experts if num_experts is not None else config.get_experts_for_layer(layer_idx))
        self.n_routed_experts = self.num_experts
        k = getattr(config, "num_experts_per_tok", None) or getattr(config, "max_active_k", MAX_ACTIVE_K)
        self.max_k = max(1, min(int(k), self.num_experts))
        self.gate_proj = nn.Linear(self.d_model, self.num_experts, bias=False)
        self.norm_topk_prob = bool(getattr(config, "norm_topk_prob", True))
        self.aux_loss_alpha = float(getattr(config, "aux_loss_alpha", 0.001))
        self.seq_aux = bool(getattr(config, "seq_aux", True))
        self.last_gate_output: Optional[GateOutput] = None
        self._pending_aux_loss = None

    def forward(self, x, valid_token_mask=None, attention_mask=None) -> GateOutput:
        if x.dim() == 2:
            bsz, seq_len = 1, x.shape[0]
            x_3d = x.unsqueeze(0)
        else:
            bsz, seq_len, _ = x.shape
            x_3d = x
        if valid_token_mask is None and attention_mask is not None:
            valid_token_mask = attention_mask
        if valid_token_mask is None:
            valid = torch.ones((bsz, seq_len), dtype=torch.bool, device=x.device)
        else:
            valid = valid_token_mask.to(device=x.device).bool().reshape(bsz, seq_len)
        valid_flat = valid.reshape(-1)

        x_flat = x_3d.reshape(-1, self.d_model)
        logits = self.gate_proj(x_flat)
        probs = F.softmax(logits.float(), dim=-1).to(logits.dtype)

        # Original DeepSeekMoE fixed-Top-K semantics: take top-k of the
        # full softmax probabilities (not a separate softmax over top logits)
        # and renormalise only when norm_topk_prob=True.
        top_scores, top_idx = torch.topk(probs, k=self.max_k, dim=-1)
        if self.norm_topk_prob:
            top_scores = top_scores / top_scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        top_weights = top_scores
        top_idx = torch.where(valid_flat[:, None], top_idx, torch.full_like(top_idx, -1))
        top_weights = top_weights.masked_fill(top_idx < 0, 0.0)

        hard = torch.zeros((x_flat.shape[0], self.num_experts), dtype=logits.dtype, device=logits.device)
        safe_idx = top_idx.clamp(min=0)
        hard.scatter_(1, safe_idx, (top_idx >= 0).to(logits.dtype))
        hard = hard * valid_flat[:, None].to(logits.dtype)

        dense_weights = torch.zeros_like(hard)
        dense_weights.scatter_add_(1, safe_idx, top_weights * (top_idx >= 0).to(logits.dtype))
        dense_weights = dense_weights.masked_fill(~valid_flat[:, None], 0.0)

        aux_loss = None
        if self.training:
            aux_loss = self.aux_loss_alpha * compute_load_loss(
                probs.reshape(bsz, seq_len, self.num_experts),
                hard.reshape(bsz, seq_len, self.num_experts),
                valid,
                self.seq_aux,
            )
            self._pending_aux_loss = aux_loss

        out = GateOutput(
            indices=top_idx,
            weights=top_weights,
            hard_mask=hard,
            valid_token_mask=valid_flat,
            probs=probs,
            aux_loss=aux_loss,
        )
        self.last_gate_output = out
        return out

    def pop_aux_loss(self):
        loss = self._pending_aux_loss
        self._pending_aux_loss = None
        return loss


# ---------------------------------------------------------------------------
# MoE layer (works for both DYNMoE and baseline Top-K gates)
# ---------------------------------------------------------------------------
_grouped_expert_forward = grouped_expert_forward


class OptimizedDeepSeekMoE(nn.Module):
    """Dropless DeepSeekMoE layer with shared and routed experts."""

    def __init__(self, config, layer_idx: int = 0, num_experts: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        e_l = int(num_experts if num_experts is not None else config.get_experts_for_layer(layer_idx))
        self.num_experts = e_l
        self.num_shared = int(config.n_shared_experts or 0)
        self.d_model = int(config.hidden_size)

        shared_inter = int(config.moe_intermediate_size) * max(1, self.num_shared)
        self.shared_experts = DeepseekMoEFFN(config, intermediate_size=shared_inter) if self.num_shared > 0 else None

        routing_type = str(getattr(config, "routing_type", "dynmoe")).lower()
        if routing_type == "topk":
            self.gate = TopKGate(config, layer_idx=layer_idx, num_experts=e_l)
        else:
            self.gate = FusedMoEGate(config, layer_idx=layer_idx, num_experts=e_l)
        self.max_k = self.gate.max_k
        self.experts = nn.ModuleList([DeepseekMoEFFN(config) for _ in range(e_l)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, d_model = hidden_states.shape
        t = bsz * seq_len
        shared_out = self.shared_experts(hidden_states) if self.shared_experts is not None else torch.zeros_like(hidden_states)

        flat_hidden = hidden_states.reshape(t, d_model)
        flat_mask = token_mask.reshape(t) if token_mask is not None else None
        gate_out = self.gate(flat_hidden, valid_token_mask=flat_mask)

        indices = gate_out.indices                      # [T, K], -1 inactive
        weights = gate_out.weights                      # [T, K], 0 inactive

        # Dropless token permutation + grouped expert GEMM over 0..E_l-1.
        # One compaction sync per layer replaces E_l per-expert device checks.
        flat_indices = indices.reshape(-1)
        flat_weights = weights.reshape(-1)
        assign_pos = torch.nonzero(flat_indices >= 0, as_tuple=False).reshape(-1)
        if assign_pos.numel() == 0:
            routed_output = flat_hidden.new_zeros((t, d_model))
        else:
            token_ids = (
                torch.arange(t, device=flat_hidden.device)
                .unsqueeze(1)
                .expand(-1, indices.shape[1])
                .reshape(-1)
            )
            assign_expert = flat_indices.index_select(0, assign_pos)
            assign_token = token_ids.index_select(0, assign_pos)
            assign_weight = flat_weights.index_select(0, assign_pos)

            order = torch.argsort(assign_expert, stable=True)
            sorted_expert = assign_expert.index_select(0, order)
            sorted_token = assign_token.index_select(0, order)
            sorted_weight = assign_weight.index_select(0, order)

            counts = torch.bincount(sorted_expert, minlength=self.num_experts)
            offsets = counts.cumsum(0)  # cumulative end offset per surviving expert
            sorted_tokens = flat_hidden.index_select(0, sorted_token)
            out_sorted = _grouped_expert_forward(self.experts, sorted_tokens, offsets)
            weighted = out_sorted * sorted_weight.unsqueeze(-1).to(out_sorted.dtype)
            routed_output = flat_hidden.new_zeros((t, d_model)).index_add(
                0, sorted_token, weighted
            )

        output = shared_out + routed_output.view(bsz, seq_len, d_model)
        return output, gate_out.aux_loss


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class DeepseekAttention(nn.Module):
    """Eager attention with correct KV-cache length handling."""

    def __init__(self, config: DeepseekConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without `layer_idx`; caching may fail."
            )
        self.attention_dropout = float(config.attention_dropout)
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = int(config.num_key_value_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = int(config.max_position_embeddings)
        self.rope_theta = float(config.rope_theta)
        self.is_causal = True
        if self.head_dim * self.num_heads != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got hidden_size={self.hidden_size}, "
                f"num_heads={self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)
        self._init_rope()

    def _init_rope(self):
        if self.config.rope_scaling is None:
            self.rotary_emb = DeepseekRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=self.rope_theta,
            )
        else:
            scaling_type = self.config.rope_scaling["type"]
            scaling_factor = self.config.rope_scaling["factor"]
            if scaling_type == "linear":
                self.rotary_emb = DeepseekLinearScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            elif scaling_type == "dynamic":
                self.rotary_emb = DeepseekDynamicNTKScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Any]]:
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        past_len = _cache_seq_length(past_key_value, self.layer_idx or 0)
        kv_seq_len = past_len + q_len
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + q_len, device=hidden_states.device).unsqueeze(0)
            position_ids = position_ids.expand(bsz, -1)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, value_states = past_key_value.update(
                key_states, value_states, int(self.layer_idx or 0), cache_kwargs
            )
        present_key_value = past_key_value

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask.to(attn_weights.dtype)
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        return attn_output, (attn_weights if output_attentions else None), present_key_value


class DeepseekSdpaAttention(DeepseekAttention):
    """SDPA attention; also supports additive 4-D masks produced by the model."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Any]]:
        if output_attentions:
            return super().forward(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=True,
                use_cache=use_cache,
                **kwargs,
            )

        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        past_len = _cache_seq_length(past_key_value, self.layer_idx or 0)
        kv_seq_len = past_len + q_len
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + q_len, device=hidden_states.device).unsqueeze(0)
            position_ids = position_ids.expand(bsz, -1)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, value_states = past_key_value.update(
                key_states, value_states, int(self.layer_idx or 0), cache_kwargs
            )
        present_key_value = past_key_value

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        dropout_p = self.attention_dropout if self.training else 0.0
        attn_mask = attention_mask
        is_causal = False
        if attn_mask is None:
            is_causal = q_len > 1 and past_len == 0
        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        return attn_output, None, present_key_value


# FlashAttention2 is optional in this environment; SDPA is the supported path.
DeepseekFlashAttention2 = DeepseekSdpaAttention


# ---------------------------------------------------------------------------
# Decoder layer / model
# ---------------------------------------------------------------------------
class DeepseekDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = int(layer_idx)
        attn_impl = getattr(config, "_attn_implementation", "sdpa")
        if attn_impl == "sdpa":
            self.self_attn = DeepseekSdpaAttention(config=config, layer_idx=layer_idx)
        else:
            self.self_attn = DeepseekAttention(config=config, layer_idx=layer_idx)

        is_moe = (
            config.n_routed_experts is not None
            and layer_idx >= int(config.first_k_dense_replace)
            and layer_idx % max(1, int(config.moe_layer_freq)) == 0
        )
        self.is_moe = bool(is_moe)
        if is_moe:
            e_l = config.get_experts_for_layer(layer_idx)
            self.mlp = OptimizedDeepSeekMoE(config, layer_idx=layer_idx, num_experts=e_l)
        else:
            self.mlp = DeepseekMLP(config)

        self.input_layernorm = DeepseekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Any] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        token_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        layer_aux_loss = None
        if self.is_moe:
            hidden_states, layer_aux_loss = self.mlp(hidden_states, token_mask=token_mask)
        else:
            hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states, layer_aux_loss)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        return outputs


def _build_4d_causal_mask(
    attention_mask: Optional[torch.Tensor],
    batch_size: int,
    seq_len: int,
    past_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Build an additive [B, 1, S, past+S] causal mask from a 2-D mask."""
    total_len = past_len + seq_len
    causal = torch.ones((seq_len, total_len), dtype=torch.bool, device=device).tril(diagonal=past_len)
    if attention_mask is None:
        if past_len == 0:
            return None
        mask = causal.unsqueeze(0).expand(batch_size, -1, -1)
    else:
        am = attention_mask.to(device)
        if am.dim() == 4:
            return am.to(dtype)
        am = am.reshape(batch_size, -1).bool()
        if am.shape[1] == seq_len and past_len > 0:
            prefix = torch.ones((batch_size, past_len), dtype=torch.bool, device=device)
            am = torch.cat([prefix, am], dim=1)
        if am.shape[1] > total_len:
            am = am[:, -total_len:]
        elif am.shape[1] < total_len:
            prefix = torch.ones((batch_size, total_len - am.shape[1]), dtype=torch.bool, device=device)
            am = torch.cat([prefix, am], dim=1)
        mask = am[:, None, None, :] & causal.unsqueeze(0).unsqueeze(0)
        mask = mask.expand(batch_size, 1, seq_len, total_len)
    additive = torch.zeros(mask.shape, dtype=dtype, device=device)
    additive.masked_fill_(~mask, torch.finfo(dtype).min)
    return additive


class DeepseekPreTrainedModel(PreTrainedModel):
    config_class = DeepseekConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DeepseekDecoderLayer"]
    _skip_keys_device_placement = "past_key_values"
    _supports_sdpa = True
    _supports_cache_class = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class DeepseekModel(DeepseekPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [DeepseekDecoderLayer(config, idx) for idx in range(config.num_hidden_layers)]
        )
        self._use_sdpa = getattr(config, "_attn_implementation", "sdpa") == "sdpa"
        self.norm = DeepseekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = bool(getattr(config, "gradient_checkpointing", False))
        self._last_aux_loss = None
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Cannot specify both input_ids and inputs_embeds")
        if input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
        else:
            raise ValueError("You must specify either input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            use_cache = False

        # Accept legacy ``(k, v)`` tuple caches as well as Cache objects.  The
        # attention layers always call ``Cache.update``; converting once here
        # fixes KV-cache propagation instead of silently dropping layer past.
        if past_key_values is not None and not isinstance(past_key_values, Cache):
            converted = None
            from_legacy = getattr(DynamicCache, "from_legacy_cache", None)
            if from_legacy is not None:
                try:
                    converted = from_legacy(past_key_values)
                except Exception:
                    converted = None
            if converted is None:
                # Build the cache manually on transformers versions without
                # ``from_legacy_cache`` so attention layers always receive a
                # Cache with ``.update(...)`` instead of a raw tuple.
                try:
                    manual = DynamicCache()
                    for layer_idx, layer_past in enumerate(past_key_values):
                        if isinstance(layer_past, (tuple, list)) and len(layer_past) >= 2:
                            manual.update(layer_past[0], layer_past[1], layer_idx, {})
                    converted = manual
                except Exception:
                    converted = None
            if converted is not None:
                past_key_values = converted
        elif use_cache and past_key_values is None:
            # Start a fresh cache object so every attention layer writes its
            # K/V into the same cache and returns it to the caller.
            past_key_values = DynamicCache()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        past_len = _cache_seq_length(past_key_values, 0) if past_key_values is not None else 0

        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + seq_length, dtype=torch.long, device=inputs_embeds.device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        # Keep a 2-D valid-token mask for routing before building the 4-D mask.
        if attention_mask is not None and attention_mask.dim() == 2:
            token_mask = attention_mask[:, -seq_length:].bool()
            if token_mask.shape[1] < seq_length:
                pad = torch.ones((batch_size, seq_length - token_mask.shape[1]), dtype=torch.bool, device=token_mask.device)
                token_mask = torch.cat([pad, token_mask], dim=1)
        else:
            token_mask = torch.ones((batch_size, seq_length), dtype=torch.bool, device=inputs_embeds.device)

        causal_mask = _build_4d_causal_mask(
            attention_mask,
            batch_size=batch_size,
            seq_len=seq_length,
            past_len=past_len,
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        total_aux_loss = None

        # Cache handling: DynamicCache mutates in place; legacy tuples are
        # collected per layer.
        cache_is_object = isinstance(past_key_values, Cache)
        next_decoder_cache = None if cache_is_object else (() if use_cache else None)

        for layer_idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if cache_is_object:
                layer_past = past_key_values if use_cache else None
            elif past_key_values is not None and use_cache:
                layer_past = past_key_values[layer_idx] if layer_idx < len(past_key_values) else None
            else:
                layer_past = None

            if self.gradient_checkpointing and self.training:
                layer_outputs = torch.utils.checkpoint.checkpoint(
                    decoder_layer,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    layer_past,
                    output_attentions,
                    use_cache,
                    token_mask,
                    use_reentrant=False,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=layer_past,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    token_mask=token_mask,
                )

            hidden_states = layer_outputs[0]
            layer_aux_loss = layer_outputs[1]
            if layer_aux_loss is not None:
                total_aux_loss = layer_aux_loss if total_aux_loss is None else total_aux_loss + layer_aux_loss

            if use_cache and not cache_is_object:
                present = layer_outputs[-1]
                next_decoder_cache = next_decoder_cache + (present,)

            if output_attentions:
                all_self_attns += (layer_outputs[2] if use_cache else layer_outputs[2],)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        self._last_aux_loss = total_aux_loss
        past_out = past_key_values if (use_cache and cache_is_object) else (next_decoder_cache if use_cache else None)

        if not return_dict:
            return tuple(
                v for v in [hidden_states, past_out, all_hidden_states, all_self_attns] if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_out,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class DeepseekForCausalLM(DeepseekPreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = DeepseekModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = outputs[0]

        loss = None
        logits = None
        chunked_training_loss = (
            labels is not None
            and self.training
            and bool(getattr(self.config, "chunked_lm_loss", True))
        )
        if chunked_training_loss:
            # Training loss is computed in token chunks so the full
            # [B, L, vocab] logits tensor is never materialised.
            loss = self._chunked_causal_lm_loss(hidden_states, labels)
        else:
            logits = self.lm_head(hidden_states).float()

        if labels is not None and not chunked_training_loss:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1).to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if loss is not None:
            aux_loss = getattr(self.model, "_last_aux_loss", None)
            if aux_loss is not None:
                loss = loss + aux_loss.to(loss.device)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def _chunked_causal_lm_loss(self, hidden_states, labels):
        """Memory-bounded shifted cross-entropy over the LM head.

        Processing one sequence row at a time keeps peak logits memory at
        ``chunk * vocab`` instead of ``batch * seq_len * vocab``.
        """
        loss_fct = CrossEntropyLoss(reduction="sum", ignore_index=-100)
        bsz, seq_len = labels.shape[0], labels.shape[1]
        device = hidden_states.device
        zero = hidden_states.sum() * 0.0
        total_loss = zero
        total_tokens = zero.detach().to(torch.float32)
        chunk = max(1, int(getattr(self.config, "loss_chunk_size", 256)))
        for row in range(bsz):
            row_hidden = hidden_states[row]
            row_labels = labels[row].reshape(seq_len).to(device)
            for start in range(0, max(seq_len - 1, 0), chunk):
                end = min(start + chunk, seq_len - 1)
                if end <= start:
                    break
                logits_chunk = self.lm_head(row_hidden[start:end]).float()
                targets = row_labels[start + 1 : end + 1]
                total_loss = total_loss + loss_fct(logits_chunk, targets)
                total_tokens = total_tokens + (targets != -100).sum().to(torch.float32)
        return total_loss / total_tokens.to(total_loss.dtype).clamp_min(1.0)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        **kwargs,
    ):
        if past_key_values is not None:
            cache_length = _cache_seq_length(past_key_values, 0)
            if isinstance(past_key_values, (tuple, list)):
                try:
                    past_length = past_key_values[0][0].shape[2]
                except Exception:
                    past_length = cache_length
            else:
                past_length = cache_length

            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length):]
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values is not None:
                position_ids = position_ids[:, -input_ids.shape[1]:]

        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        if isinstance(past_key_values, Cache):
            if hasattr(past_key_values, "reorder_cache"):
                past_key_values.reorder_cache(beam_idx)
            return past_key_values
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
            )
        return reordered_past


class DeepseekForSequenceClassification(DeepseekPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = DeepseekModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        transformer_outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = transformer_outputs[0]
        logits = self.score(hidden_states)
        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        if attention_mask is not None:
            sequence_lengths = attention_mask.long().sum(dim=-1) - 1
        else:
            sequence_lengths = torch.full((batch_size,), hidden_states.shape[1] - 1, dtype=torch.long, device=logits.device)
        pooled_logits = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif labels.dtype in (torch.long, torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"
            if self.config.problem_type == "regression":
                loss = MSELoss()(pooled_logits.squeeze(), labels.squeeze())
            elif self.config.problem_type == "single_label_classification":
                loss = CrossEntropyLoss()(pooled_logits.view(-1, self.num_labels), labels.view(-1))
            else:
                loss = BCEWithLogitsLoss()(pooled_logits, labels)
        if not return_dict:
            output = (pooled_logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output
        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=pooled_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )


# ---------------------------------------------------------------------------
# Empirical threshold calibration
# ---------------------------------------------------------------------------
@torch.no_grad()
def calibrate_model_thresholds(
    model: nn.Module,
    batches: Sequence[Dict[str, torch.Tensor]],
    target_k: float = 3.0,
    device: Optional[Any] = None,
    max_batches: int = 16,
) -> Dict[str, Any]:
    """Calibrate DYNMoE thresholds on real batches to target mean active k.

    Thresholds are compared against ``sigmoid(gate_logits + expert_bias)``.
    For each layer we choose a common probability threshold tau such that the
    mean number of experts with ``p > tau`` is ``target_k``, then store
    ``logit(tau)`` in the trainable threshold parameters.  After hard pruning
    this should be called again because E_l changed.
    """
    model = model.module if hasattr(model, "module") else model
    was_training = model.training
    model.eval()

    from ..training_utils.routing_metrics import get_moe_layers

    moe_layers = get_moe_layers(model)
    gates = [layer.gate for layer in moe_layers if isinstance(getattr(layer, "gate", None), FusedMoEGate)]
    if not gates:
        if was_training:
            model.train()
        return {"calibrated": False, "reason": "no DYNMoE gates", "layers": []}

    collected: List[List[torch.Tensor]] = [[] for _ in gates]
    handles = []

    def make_hook(idx):
        def hook(module, inputs, output):
            try:
                valid = output.valid_token_mask
                p = output.probs[valid]
                if p.numel() > 0:
                    collected[idx].append(p.detach())
            except Exception:
                pass
        return hook

    for idx, gate in enumerate(gates):
        handles.append(gate.register_forward_hook(make_hook(idx)))

    backbone = getattr(model, "model", model)
    try:
        for batch_idx, batch in enumerate(batches):
            if batch_idx >= int(max_batches):
                break
            kwargs = {}
            for key in ("input_ids", "attention_mask", "position_ids"):
                if key in batch and torch.is_tensor(batch[key]):
                    kwargs[key] = batch[key].to(device or next(model.parameters()).device)
            if "input_ids" not in kwargs and "inputs_embeds" not in kwargs:
                continue
            backbone(**kwargs, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()

    stats = []
    for idx, gate in enumerate(gates):
        e_l = gate.num_experts
        k_goal = max(float(gate.min_k), min(float(target_k), float(gate.max_k)))
        if not collected[idx]:
            stats.append({"layer_idx": idx, "E_l": e_l, "calibrated": False})
            continue
        probs = torch.cat(collected[idx], dim=0).float().cpu()   # [N, E]
        # Bisection for a scalar probability threshold tau with mean active k = k_goal.
        # Effective active count matches forward: zero-activation rows fall back
        # to deterministic Top-1, and rows above the cap are truncated to max_k.
        def _effective_k(tau_prob):
            count = (probs > tau_prob).sum(dim=1)
            count = count.clamp(min=1, max=int(gate.max_k))
            return float(count.float().mean().item())

        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            active = _effective_k(mid)
            if active > k_goal:
                lo = mid
            else:
                hi = mid
        tau = float(0.5 * (lo + hi))
        tau = min(max(tau, 1e-6), 1.0 - 1e-6)
        raw = float(math.log(tau / (1.0 - tau)))
        gate.thresholds.data.fill_(raw)
        if distributed_info()[0]:
            broadcast_tensor(gate.thresholds.data, src=0)
        measured = _effective_k(tau)
        stats.append(
            {
                "layer_idx": idx,
                "E_l": e_l,
                "calibrated": True,
                "threshold_prob": tau,
                "threshold_raw": raw,
                "measured_k": measured,
                "target_k": k_goal,
                "num_tokens": int(probs.shape[0]),
            }
        )
    return {"calibrated": True, "target_k": float(target_k), "layers": stats}


__all__ = [
    "DeepseekConfig",
    "DeepseekModel",
    "DeepseekForCausalLM",
    "DeepseekForSequenceClassification",
    "DeepseekPreTrainedModel",
    "DeepseekDecoderLayer",
    "DeepseekAttention",
    "DeepseekSdpaAttention",
    "DeepseekFlashAttention2",
    "DeepseekMLP",
    "DeepseekMoEFFN",
    "OptimizedDeepSeekMoE",
    "FusedMoEGate",
    "TopKGate",
    "GateOutput",
    "calibrate_model_thresholds",
    "AdaptiveExpertTuningCallback",
]
