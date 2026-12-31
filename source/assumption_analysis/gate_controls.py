"""Temporary evaluation-time controls for the unmodified baseline model.

The original ``source/deepseek_baseline`` model is never edited.  These context
managers temporarily patch the gate forward / expert output for inference-only
counterfactual analysis and restore everything afterwards.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import MethodType
from typing import Dict, List

import torch
import torch.nn.functional as F

from ..training_utils.routing_metrics import get_moe_layers


@contextmanager
def top_r_gate_context(model, top_r: int, renormalize: bool = True):
    """Temporarily keep only Top-r experts at the baseline router.

    Reproduces the original ``MoEGate`` scoring exactly (full-softmax scores,
    ``torch.topk``) but with ``k = top_r``.  When ``renormalize=True`` the
    selected r weights sum to 1.0 (counterfactual truncation protocol).
    Also temporarily sets each baseline MoE layer's
    ``num_experts_per_tok = r`` so its original eval dispatch
    (``moe_infer``) maps assignments back to tokens with the right stride.
    """
    top_r = int(top_r)
    if top_r < 1:
        raise ValueError(f"top_r must be >= 1, got {top_r}")
    layers = get_moe_layers(model)
    if not layers:
        raise ValueError("No MoE layers found in model")

    saved = []
    for layer in layers:
        gate = getattr(layer, "gate", None)
        if gate is None or not hasattr(gate, "weight"):
            raise TypeError(
                "top_r_gate_context expects the original baseline MoEGate "
                "with a `.weight` parameter."
            )
        top_k = int(getattr(gate, "top_k", getattr(layer, "num_experts_per_tok", 0)))
        if top_r > top_k:
            raise ValueError(f"top_r={top_r} exceeds gate top_k={top_k}")
        if top_r > int(gate.weight.shape[0]):
            raise ValueError(f"top_r={top_r} exceeds number of experts")

        had_fwd = "forward" in gate.__dict__
        prev_fwd = gate.__dict__.get("forward")
        had_tok = "num_experts_per_tok" in layer.__dict__
        prev_tok = layer.__dict__.get("num_experts_per_tok")

        def _truncated_forward(self, hidden_states, _r=top_r, _renorm=renormalize):
            bsz, seq_len, hidden = hidden_states.shape
            flat = hidden_states.view(-1, hidden)
            logits = F.linear(flat, self.weight, None)
            scores = logits.softmax(dim=-1)
            k = min(_r, scores.shape[-1])
            topk_weight, topk_idx = torch.topk(scores, k=k, dim=-1, sorted=False)
            if _renorm:
                # Counterfactual truncation protocol: selected weights sum to 1,
                # including r=1 (where the single kept weight becomes 1.0).
                topk_weight = topk_weight / (
                    topk_weight.sum(dim=-1, keepdim=True) + 1e-20
                )
            elif k > 1 and getattr(self, "norm_topk_prob", False):
                topk_weight = topk_weight / (
                    topk_weight.sum(dim=-1, keepdim=True) + 1e-20
                )
            return topk_idx, topk_weight, None

        gate.forward = MethodType(_truncated_forward, gate)
        layer.num_experts_per_tok = top_r
        saved.append((layer, gate, had_fwd, prev_fwd, had_tok, prev_tok))

    try:
        yield
    finally:
        for layer, gate, had_fwd, prev_fwd, had_tok, prev_tok in saved:
            if had_fwd:
                gate.__dict__["forward"] = prev_fwd
            else:
                gate.__dict__.pop("forward", None)
            if had_tok:
                layer.__dict__["num_experts_per_tok"] = prev_tok
            else:
                layer.__dict__.pop("num_experts_per_tok", None)


class RoutingCapture:
    """Context manager capturing the latest Top-K expert indices per layer."""

    def __init__(self, model) -> None:
        self.latest: Dict[int, torch.Tensor] = {}
        self._handles: List[object] = []
        layers = get_moe_layers(model)
        for layer_idx, layer in enumerate(layers):
            gate = getattr(layer, "gate", None)
            if gate is None:
                continue
            handle = gate.register_forward_hook(
                lambda module, inputs, output, _idx=layer_idx: self._record(_idx, output)
            )
            self._handles.append(handle)

    def _record(self, layer_idx: int, output) -> None:
        indices = None
        if hasattr(output, "indices"):
            indices = output.indices
        elif isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
            indices = output[0]
        if torch.is_tensor(indices):
            self.latest[layer_idx] = indices.detach()

    def clear(self) -> None:
        self.latest = {}

    def close(self) -> None:
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def capture_gate_routing(model) -> RoutingCapture:
    """Return a ``with``-usable capture of gate Top-K indices per MoE layer."""
    return RoutingCapture(model)


@contextmanager
def mute_expert_context(layer, expert_id: int):
    """Temporarily replace one routed expert's output with zeros."""
    expert_id = int(expert_id)
    expert = layer.experts[expert_id]

    def _zero_hook(module, inputs, output):
        if torch.is_tensor(output):
            return torch.zeros_like(output)
        if isinstance(output, (tuple, list)):
            return type(output)(
                torch.zeros_like(t) if torch.is_tensor(t) else t for t in output
            )
        return output

    handle = expert.register_forward_hook(_zero_hook)
    try:
        yield
    finally:
        handle.remove()


__all__ = [
    "top_r_gate_context",
    "RoutingCapture",
    "capture_gate_routing",
    "mute_expert_context",
]
