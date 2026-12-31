"""Hard-pruning policy and stage-boundary compaction for DYNMoE.

The callback never deletes experts inside ``on_step_end``.  During a stage it
only updates router biases and records an audited ``keep_indices`` plan from
all-reduced routing counts.  Physical compaction is applied by
:meth:`apply_pending_plan` at the clean stage boundary (after
``trainer.train()``) and the caller must then launch the next stage in a fresh
process with a fresh DeepSpeed engine/optimizer/scheduler.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from transformers import TrainerCallback

from ..precision_utils import broadcast_tensor, distributed_info
from ..training_utils.routing_metrics import get_moe_layers, layer_gate, layer_n_experts
from .config import (
    AUDIT_STEPS,
    BIAS_UPDATE_INTERVAL,
    CLEAR_CACHE_EVERY,
    MIN_ACTIVE_EXPERTS,
    PRUNE_EMA_DECAY,
    PRUNE_HYSTERESIS,
    PRUNE_MAX_FRACTION,
    PRUNE_THRESHOLD,
    PRUNE_USAGE_FRACTION,
    PRUNE_WARMUP_STEPS,
)


def _unwrap(model):
    return model.module if hasattr(model, "module") else model


class AdaptiveExpertTuningCallback(TrainerCallback):
    """Loss-free bias updates + audited hard-pruning plans.

    Parameters mirror :mod:`deepseek_dynamics_routing.config`.  ``audit_steps``
    is only an audit cadence: no pruning is considered before
    ``prune_warmup_steps`` has elapsed.
    """

    def __init__(
        self,
        audit_steps: int = AUDIT_STEPS,
        prune_threshold: float = PRUNE_THRESHOLD,
        min_active_experts: int = MIN_ACTIVE_EXPERTS,
        bias_update_interval: int = BIAS_UPDATE_INTERVAL,
        clear_cache_every: int = CLEAR_CACHE_EVERY,
        prune_warmup_steps: int = PRUNE_WARMUP_STEPS,
        prune_usage_fraction: Optional[float] = None,
        prune_ema_decay: float = PRUNE_EMA_DECAY,
        prune_hysteresis: int = PRUNE_HYSTERESIS,
        prune_max_fraction: float = PRUNE_MAX_FRACTION,
        max_active_k: int = 6,
        **kwargs,
    ):
        self.audit_steps = max(1, int(audit_steps))
        self.prune_warmup_steps = max(0, int(prune_warmup_steps))
        self.prune_usage_fraction = float(
            prune_usage_fraction if prune_usage_fraction is not None else prune_threshold
        )
        self.prune_ema_decay = float(prune_ema_decay)
        self.prune_hysteresis = max(1, int(prune_hysteresis))
        self.prune_max_fraction = float(prune_max_fraction)
        self.min_active_experts = max(1, int(min_active_experts))
        self.max_active_k = max(1, int(max_active_k))
        self.bias_update_interval = max(1, int(bias_update_interval))
        # Kept only for constructor compatibility; periodic empty_cache is not
        # used (it hurts throughput under ZeRO-2).
        self.clear_cache_every = int(clear_cache_every)

        self.gates: List[Any] = []
        self.moe_layers: List[Any] = []
        self.n_experts_per_layer: List[int] = []
        self.audit_history: List[Dict[str, Any]] = []
        self.pending_plan: Optional[Dict[str, Any]] = None
        self.last_compaction: Optional[Dict[str, Any]] = None
        self._last_bias_step = None
        self._last_audit_step = None

    # -- hooks -------------------------------------------------------------
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self._refresh_references(model)

    def _refresh_references(self, model):
        self.gates = []
        self.moe_layers = []
        self.n_experts_per_layer = []
        if model is None:
            return
        unwrapped = _unwrap(model)
        for layer in get_moe_layers(unwrapped):
            gate = layer_gate(layer)
            if gate is None:
                continue
            self.moe_layers.append(layer)
            self.gates.append(gate)
            self.n_experts_per_layer.append(int(layer_n_experts(layer)))

    def on_step_end(self, args, state, control, model=None, **kwargs):
        step = int(getattr(state, "global_step", 0) or 0)
        if step <= 0 or model is None:
            return
        if not self.gates:
            self._refresh_references(model)

        # Loss-free bias updates.  Gate.forward() has already all-reduced the
        # counters, so every rank applies the same update here.
        if step % self.bias_update_interval == 0 and step != self._last_bias_step:
            for gate in self.gates:
                if hasattr(gate, "update_loss_free_bias"):
                    gate.update_loss_free_bias()
            self._last_bias_step = step

        # Audit only after routing has warmed up; decisions are for a future
        # stage boundary, never a physical deletion inside the training loop.
        if (
            step >= self.prune_warmup_steps
            and step % self.audit_steps == 0
            and step != self._last_audit_step
        ):
            self._last_audit_step = step
            self.audit_and_plan(step, args=args)

    # -- auditing / planning ----------------------------------------------
    @torch.no_grad()
    def audit_and_plan(self, step: int, args=None) -> Dict[str, Any]:
        if not self.gates:
            return {"step": int(step), "layers": []}

        layers_payload: List[Dict[str, Any]] = []
        any_pruned = False
        for layer_idx, (layer, gate) in enumerate(zip(self.moe_layers, self.gates)):
            e_l = int(layer_n_experts(layer))
            device = getattr(gate, "expert_bias", torch.empty(0)).device
            local_counts = getattr(gate, "audit_counts", None)
            if local_counts is None or local_counts.numel() != e_l:
                local = torch.zeros(e_l, dtype=torch.float64, device=device)
            else:
                local = local_counts.detach().to(dtype=torch.float64, device=device).clone()
            # All ranks participate in the same per-layer collective.
            inited, _, world, _ = distributed_info()
            if inited and world > 1:
                from ..precision_utils import all_reduce_sum_tensor

                window_counts = all_reduce_sum_tensor(local)
            else:
                window_counts = local
            if hasattr(gate, "audit_counts"):
                gate.audit_counts.zero_()

            total = window_counts.sum()
            # Detect a zero window without relying on a device scalar Python
            # branch: use a safe denominator and mask the update.
            safe_total = total.clamp_min(1.0)
            window_fraction = torch.where(
                total > 0.0, window_counts / safe_total, torch.zeros_like(window_counts)
            )
            ema = getattr(gate, "usage_ema", None)
            if ema is None or ema.numel() != e_l:
                ema = torch.full((e_l,), 1.0 / max(e_l, 1), dtype=torch.float64, device=device)
                gate.register_buffer("usage_ema", ema, persistent=False)
            else:
                ema = ema.to(dtype=torch.float64, device=device)
            # Update EMA only when the window contains assignments.
            new_ema = self.prune_ema_decay * ema + (1.0 - self.prune_ema_decay) * window_fraction
            ema.copy_(torch.where(total > 0.0, new_ema, ema))
            gate.usage_ema = ema

            relative_usage = ema * float(e_l)
            below = relative_usage < float(self.prune_usage_fraction)
            if hasattr(gate, "audit_low_streak"):
                streak = gate.audit_low_streak.to(device=device, dtype=torch.long)
            else:
                streak = torch.zeros(e_l, dtype=torch.long, device=device)
                gate.register_buffer("audit_low_streak", streak, persistent=False)
            streak.copy_(torch.where(below, streak + 1, torch.zeros_like(streak)))
            gate.audit_low_streak = streak

            floor = min(e_l, max(int(self.max_active_k), int(self.min_active_experts)))
            eligible = (streak >= self.prune_hysteresis).detach().cpu().tolist()
            ema_cpu = ema.detach().cpu().tolist()
            rel_cpu = relative_usage.detach().cpu().tolist()
            candidates = [i for i in range(e_l) if eligible[i]]

            remove_budget = max(0, e_l - floor)
            cap = max(1, int(e_l * float(self.prune_max_fraction))) if remove_budget > 0 else 0
            n_remove = min(len(candidates), remove_budget, cap)
            # Deterministic ordering: lowest EMA usage, then lowest old id.
            candidates.sort(key=lambda i: (float(ema_cpu[i]), int(i)))
            pruned = sorted(candidates[:n_remove]) if n_remove > 0 else []
            pruned_set = set(pruned)
            keep = [i for i in range(e_l) if i not in pruned_set]
            old_to_new = {str(old): new for new, old in enumerate(keep)}
            if pruned:
                any_pruned = True

            layers_payload.append(
                {
                    "layer_idx": int(layer_idx),
                    "decoder_layer_idx": int(getattr(layer, "layer_idx", layer_idx)),
                    "E_l": int(e_l),
                    "keep_indices": keep,
                    "pruned_indices": pruned,
                    "old_to_new": old_to_new,
                    "relative_usage": [float(v) for v in rel_cpu],
                    "usage_ema": [float(v) for v in ema_cpu],
                    "relative_usage_threshold": float(self.prune_usage_fraction),
                    "window_counts": [float(v) for v in window_counts.detach().cpu().tolist()],
                }
            )

        plan = {"step": int(step), "any_pruned": bool(any_pruned), "layers": layers_payload}
        self._synchronize_plan(plan)
        self.pending_plan = plan
        self.audit_history.append(
            {
                "step": int(step),
                "any_pruned": plan["any_pruned"],
                "per_layer": [
                    {"layer_idx": l["layer_idx"], "E_l": l["E_l"],
                     "keep_indices": l["keep_indices"], "pruned_indices": l["pruned_indices"]}
                    for l in plan["layers"]
                ],
            }
        )
        if plan["any_pruned"]:
            self._write_plan(plan, args)
        return plan

    def _synchronize_plan(self, plan: Dict[str, Any]) -> None:
        """Broadcast the pruning decision/keep indices from rank 0.

        Counts should already agree because every rank all-reduced them; this
        broadcast makes the *decision* authoritative even if a rank's floating
        point tie-breaking differed.
        """
        if not plan.get("layers"):
            return
        inited, rank, world, _ = distributed_info()
        if not inited or world <= 1:
            return
        first_gate = self.gates[0]
        device = getattr(first_gate, "expert_bias", torch.empty(0)).device
        max_e = max(int(l["E_l"]) for l in plan["layers"])
        keep_tensor = torch.full(
            (len(plan["layers"]), max_e), -1, dtype=torch.long, device=device
        )
        if rank == 0:
            for pos, layer_plan in enumerate(plan["layers"]):
                keep = [int(i) for i in layer_plan["keep_indices"]]
                if keep:
                    keep_tensor[pos, : len(keep)] = torch.tensor(keep, dtype=torch.long, device=device)
        keep_tensor = broadcast_tensor(keep_tensor, src=0)
        rows = keep_tensor.detach().cpu().tolist()
        any_pruned = False
        for pos, layer_plan in enumerate(plan["layers"]):
            e_l = int(layer_plan["E_l"])
            keep = [int(i) for i in rows[pos] if int(i) >= 0]
            keep = sorted(set(i for i in keep if 0 <= i < e_l))
            if not keep:
                keep = list(range(e_l))
            layer_plan["keep_indices"] = keep
            layer_plan["pruned_indices"] = [i for i in range(e_l) if i not in set(keep)]
            layer_plan["old_to_new"] = {str(old): new for new, old in enumerate(keep)}
            if layer_plan["pruned_indices"]:
                any_pruned = True
        plan["any_pruned"] = bool(any_pruned)

    def _write_plan(self, plan: Dict[str, Any], args=None) -> None:
        inited, rank, _, _ = distributed_info()
        if inited and rank != 0:
            return
        output_dir = getattr(args, "output_dir", None) if args is not None else None
        if not output_dir:
            return
        try:
            os.makedirs(output_dir, exist_ok=True)
            path = os.path.join(output_dir, "pruning_plan.json")
            payload = {
                "latest": plan,
                "audits": self.audit_history,
                "note": (
                    "Plan only. Experts are physically removed at the stage "
                    "boundary by apply_pending_plan(); no in-loop compaction."
                ),
            }
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
        except OSError:
            pass

    # -- stage boundary ----------------------------------------------------
    def apply_pending_plan(self, model) -> Optional[Dict[str, Any]]:
        """Physically compact the model according to ``pending_plan``.

        Must be called on every rank at a clean stage boundary.  It does not
        save anything and does not touch optimizer/DeepSpeed state; callers
        save rank-0 checkpoint+metadata, barrier, and restart for the next
        stage.  Returns a JSON-serialisable compaction report, or ``None`` if
        no layer is pruned.
        """
        unwrapped = _unwrap(model)
        if self.pending_plan is None:
            return None
        if not any(layer_plan.get("pruned_indices") for layer_plan in self.pending_plan.get("layers", [])):
            return None

        moe_layers = get_moe_layers(unwrapped)
        layers_by_idx = {int(l["layer_idx"]): l for l in self.pending_plan["layers"]}
        retained_original_ids: List[List[int]] = []
        old_to_new_layers: List[Dict[str, int]] = []
        compacted = []

        for layer_pos, layer in enumerate(moe_layers):
            layer_plan = layers_by_idx.get(layer_pos)
            if layer_plan is None:
                retained_original_ids.append(list(range(layer_n_experts(layer))))
                old_to_new_layers.append({str(i): i for i in range(layer_n_experts(layer))})
                continue
            old_ids = list(range(int(layer_plan["E_l"])))
            keep = [int(i) for i in layer_plan["keep_indices"]]
            keep = [i for i in keep if 0 <= i < len(layer.experts)]
            if not keep:
                keep = old_ids
            floor = min(
                len(old_ids),
                max(int(self.max_active_k), int(self.min_active_experts)),
            )
            if len(keep) < floor:
                raise RuntimeError(
                    f"Refusing compaction below floor for layer {layer_pos}: "
                    f"E_l={len(keep)} < {floor}"
                )
            # Preserve the exact old ordering; remap IDs to 0..E_l-1.
            gate = layer_gate(layer)
            gate.compact(keep)
            layer.experts = nn.ModuleList([layer.experts[old] for old in keep])
            layer.num_experts = len(keep)
            layer.max_k = int(getattr(gate, "max_k", layer.max_k))
            retained_original_ids.append(list(keep))
            old_to_new_layers.append({str(old): new for new, old in enumerate(keep)})
            compacted.append(
                {
                    "layer_idx": layer_pos,
                    "old_E_l": int(len(old_ids)),
                    "new_E_l": int(len(keep)),
                    "keep_indices": list(keep),
                    "pruned_indices": [i for i in old_ids if i not in set(keep)],
                    "old_to_new": {str(old): new for new, old in enumerate(keep)},
                }
            )

        # Update metadata in config before writing config.json.  No tensors.
        evicted = [i for i in range(getattr(unwrapped.config, "num_hidden_layers", 0))
                   if any(int(getattr(l, "layer_idx", -1)) == i for l in moe_layers)]
        full_epl = []
        moe_cursor = 0
        for decoder_idx in range(int(getattr(unwrapped.config, "num_hidden_layers", 0))):
            if decoder_idx in evicted:
                full_epl.append(int(len(moe_layers[moe_cursor].experts)))
                moe_cursor += 1
            else:
                full_epl.append(0)
        if len(full_epl) == int(getattr(unwrapped.config, "num_hidden_layers", 0)) and moe_cursor == len(moe_layers):
            unwrapped.config.experts_per_layer = full_epl
        unwrapped.config.active_expert_ids = retained_original_ids
        unwrapped.config.old_to_new = old_to_new_layers
        unwrapped.config.compaction_count = int(getattr(unwrapped.config, "compaction_count", 0)) + 1
        # n_routed_experts stays the nominal 64-slot value.

        # Verify the metadata, router tensors, and expert lists agree after
        # every compaction before anything is saved.
        for layer in moe_layers:
            gate = layer_gate(layer)
            n_experts = int(layer_n_experts(layer))
            if len(layer.experts) != n_experts:
                raise RuntimeError("Compacted expert list length does not match E_l")
            if hasattr(gate, "gate_proj") and gate.gate_proj.weight.shape[0] != n_experts:
                raise RuntimeError("Compacted gate projection rows do not match E_l")
            if hasattr(gate, "thresholds") and gate.thresholds.numel() != n_experts:
                raise RuntimeError("Compacted threshold vector does not match E_l")
            if hasattr(gate, "expert_bias") and gate.expert_bias.numel() != n_experts:
                raise RuntimeError("Compacted expert_bias vector does not match E_l")

        report = {
            "step": self.pending_plan.get("step"),
            "compaction_count": int(unwrapped.config.compaction_count),
            "nominal_n_routed_experts": int(getattr(unwrapped.config, "nominal_n_routed_experts", getattr(unwrapped.config, "n_routed_experts", 64))),
            "experts_per_layer": list(getattr(unwrapped.config, "experts_per_layer", []) or []),
            "active_expert_ids": retained_original_ids,
            "old_to_new": old_to_new_layers,
            "layers": compacted,
        }
        self.last_compaction = report
        self.pending_plan = None
        return report

    def mark_compacted(self, report: Dict[str, Any], model=None) -> None:
        """Invalidate stale gate references after physical compaction."""
        self.last_compaction = report
        self.pending_plan = None
        self._refresh_references(model)


__all__ = ["AdaptiveExpertTuningCallback"]
