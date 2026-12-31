"""Architecture-derived threshold calculator and trained-checkpoint stats.

Formula (logit-space cutoff):

    G(k*) = sigma_L * Phi^{-1}(1 - k* / E_l),    sigma_L = sigma_w * sqrt(d)

where ``d`` and ``E_l`` are read from the live ``gate_proj.weight``,
``sigma_w`` is the measured gate-weight std, and ``Phi^{-1}`` is the inverse
standard-normal CDF.  The softmax/sigmoid-probability threshold is
``tau = sigmoid(G)``.

Notebook usage is intentionally tiny::

    from source.deepseek_dynamics_routing import (
        architecture_threshold_seed,
        report_trained_threshold_statistics,
    )
    THRESHOLD_INIT_SEED = architecture_threshold_seed()
    threshold_stats = report_trained_threshold_statistics()
"""
from __future__ import annotations

import math
import os

import torch

from .config import THRESHOLD_TARGET_K
from ..training_utils.routing_metrics import get_moe_layers


def phi_inv(p: float) -> float:
    """Inverse standard-normal CDF ``Phi^{-1}(p)`` with finite clamping."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    t = torch.tensor(p, dtype=torch.float64)
    try:
        return float(torch.special.ndtri(t))
    except AttributeError:  # older torch
        from torch.distributions import Normal

        return float(Normal(0.0, 1.0).icdf(t))


def _gate_k_goal(gate, e_l: int, target_k: float) -> float:
    lo = float(getattr(gate, "min_k", 1))
    hi = float(getattr(gate, "max_k", e_l))
    return max(lo, min(float(target_k), hi))


def _dynmoe_gates(model):
    """Return ``(layer_pos, layer, gate)`` for gates that own thresholds."""
    model = model.module if hasattr(model, "module") else model
    out = []
    for pos, layer in enumerate(get_moe_layers(model)):
        gate = getattr(layer, "gate", None)
        if gate is not None and hasattr(gate, "thresholds"):
            out.append((pos, layer, gate))
    return out


@torch.no_grad()
def architecture_threshold_seed(
    hidden_size: int = 512,
    initializer_range: float = 0.018,
    n_routed_experts: int = 64,
    target_k: float = THRESHOLD_TARGET_K,
    verbose: bool = True,
) -> float:
    """Return the architecture formula seed ``G(k*)`` (logit space).

    ``sigma_w`` is ``DeepseekConfig.initializer_range`` (the pre-training
    weight std), ``d = hidden_size`` and ``E_l = n_routed_experts``.  The
    trainer still calibrates thresholds empirically before step 1.
    """
    e_l = int(n_routed_experts)
    if e_l <= 1:
        raise ValueError(f"n_routed_experts must be > 1, got {e_l}")
    sigma_l = float(initializer_range) * math.sqrt(float(hidden_size))
    k_goal = max(1.0, min(float(target_k), float(e_l)))
    z = phi_inv(1.0 - k_goal / float(e_l))
    g_logit = sigma_l * z
    tau = float(torch.sigmoid(torch.tensor(g_logit, dtype=torch.float64)).item())
    if verbose:
        print(
            f"d={int(hidden_size)}  sigma_w={float(initializer_range):.5f}  "
            f"sigma_L={sigma_l:.4f}  Phi^-1(1 - {k_goal:g}/{e_l})={z:.4f}  "
            f"G={g_logit:.4f}  tau={tau:.4f}"
        )
    return float(g_logit)


@torch.no_grad()
def architecture_threshold_report(model, target_k: float | None = None):
    """Read d, E_l, sigma_w from each DYNMoE gate and evaluate the formula."""
    model = model.module if hasattr(model, "module") else model
    cfg = getattr(model, "config", None)
    if target_k is None:
        target_k = float(getattr(cfg, "threshold_target_k", THRESHOLD_TARGET_K))

    rows = []
    for pos, layer, gate in _dynmoe_gates(model):
        W = getattr(getattr(gate, "gate_proj", None), "weight", None)
        if W is None:
            continue
        W = W.detach().float()
        E, d = W.shape  # E_l (post-pruning), hidden size d
        k_goal = _gate_k_goal(gate, E, target_k)

        sigma_w = float(W.std(unbiased=False))
        sigma_l = sigma_w * math.sqrt(float(d))
        z = phi_inv(1.0 - k_goal / float(E))
        g_logit = sigma_l * z
        tau = float(torch.sigmoid(torch.tensor(g_logit, dtype=torch.float64)).item())

        bias = getattr(gate, "expert_bias", None)
        bias_std = (
            float(bias.detach().float().std(unbiased=False))
            if bias is not None and bias.numel() > 1
            else 0.0
        )
        current_raw = float(gate.thresholds.detach().float().mean().item())
        current_tau = float(torch.sigmoid(gate.thresholds.detach().float()).mean().item())

        rows.append(
            {
                "layer": int(getattr(layer, "layer_idx", pos)),
                "d": int(d),
                "E_l": int(E),
                "k_star": float(k_goal),
                "sigma_w": sigma_w,
                "sigma_L": sigma_l,
                "phi_inv": z,
                "G_logit": g_logit,
                "tau_prob": tau,
                "bias_std": bias_std,
                "current_thresh": current_raw,
                "current_tau_prob": current_tau,
            }
        )
    return rows


@torch.no_grad()
def apply_architecture_thresholds(model, target_k: float | None = None):
    """Write the formula cutoff into every FusedMoEGate and return the report."""
    model = model.module if hasattr(model, "module") else model
    rows = architecture_threshold_report(model, target_k=target_k)
    by_layer = {int(r["layer"]): r for r in rows}
    for pos, layer, gate in _dynmoe_gates(model):
        key = int(getattr(layer, "layer_idx", pos))
        r = by_layer.get(key)
        if r is None:
            continue
        gate.thresholds.data.fill_(float(r["G_logit"]))
    return rows


@torch.no_grad()
def empirical_logit_report(
    model,
    batches,
    target_k: float | None = None,
    device=None,
    max_batches: int = 16,
):
    """Empirical sigma_L and (1 - k*/E_l) quantile from real batches.

    Mirrors ``calibrate_model_thresholds`` (forward hooks on gate probs), but
    reports numbers instead of writing thresholds.  Baseline Top-K gates are
    skipped (they own no thresholds).
    """
    model = model.module if hasattr(model, "module") else model
    cfg = getattr(model, "config", None)
    if target_k is None:
        target_k = float(getattr(cfg, "threshold_target_k", THRESHOLD_TARGET_K))

    gate_infos = _dynmoe_gates(model)
    if not gate_infos:
        return []
    layers = [layer for _, layer, _ in gate_infos]
    gates = [gate for _, _, gate in gate_infos]
    captured = [[] for _ in gates]
    handles = []

    def make_hook(i):
        def hook(mod, inp, out):
            try:
                probs = getattr(out, "probs", None)
                valid = getattr(out, "valid_token_mask", None)
                if probs is None:
                    return
                if valid is not None:
                    probs = probs[valid]
                if probs.numel():
                    captured[i].append(probs.detach().float().cpu())
            except Exception:
                pass

        return hook

    for i, g in enumerate(gates):
        handles.append(g.register_forward_hook(make_hook(i)))

    was_training = model.training
    model.eval()
    backbone = getattr(model, "model", model)
    dev = device or next(model.parameters()).device
    try:
        for bi, batch in enumerate(batches):
            if bi >= int(max_batches):
                break
            kw = {
                k: v.to(dev)
                for k, v in batch.items()
                if k in ("input_ids", "attention_mask", "position_ids")
                and torch.is_tensor(v)
            }
            if "input_ids" not in kw and "inputs_embeds" not in kw:
                continue
            backbone(**kw, use_cache=False, return_dict=True)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    out = []
    for pos, layer, g, pts in zip(
        [p for p, _, _ in gate_infos], layers, gates, captured
    ):
        if not pts:
            continue
        p = torch.cat(pts, 0).clamp(1e-6, 1.0 - 1e-6)
        logits = torch.logit(p)
        e_l = int(logits.shape[1])
        k_goal = _gate_k_goal(g, e_l, target_k)
        q = float(
            torch.quantile(
                logits.flatten(), min(max(1.0 - k_goal / float(e_l), 1e-6), 1.0 - 1e-6)
            ).item()
        )
        out.append(
            {
                "layer": int(getattr(layer, "layer_idx", pos)),
                "E_l": e_l,
                "k_star": float(k_goal),
                "sigma_L_emp": float(logits.std(unbiased=False).item()),
                "G_emp": q,
                "tau_emp": float(torch.sigmoid(torch.tensor(q, dtype=torch.float64)).item()),
            }
        )
    return out


@torch.no_grad()
def report_trained_threshold_statistics(
    final_dir: str | None = None,
    val_data_path: str | None = None,
    target_k: float | None = None,
    batch_size: int = 8,
    num_batches: int = 16,
    device=None,
    verbose: bool = True,
):
    """Load the trained DYNMoE checkpoint and print threshold statistics.

    Returns ``{"final_dir", "target_k", "architecture", "empirical"}``.
    Defaults load ``<OUTPUT_DEEPSEEK_DYNMOE>/final`` and
    ``DEFAULT_VAL_PATH`` so the notebook call can be a single function call.
    """
    from datasets import load_from_disk
    from transformers import DataCollatorForLanguageModeling

    from ..data_preprocessing.config import DEFAULT_VAL_PATH
    from ..evaluation.model_loading import load_model_and_tokenizer
    from ..training_utils.config import OUTPUT_DEEPSEEK_DYNMOE
    from .stage_utils import calibration_batches

    if final_dir is None:
        final_dir = os.path.join(OUTPUT_DEEPSEEK_DYNMOE, "final")
    if val_data_path is None:
        val_data_path = DEFAULT_VAL_PATH
    if target_k is None:
        target_k = float(THRESHOLD_TARGET_K)

    model, tokenizer = load_model_and_tokenizer(
        str(final_dir), device=device, training=False
    )
    dev = device or next(model.parameters()).device
    arch_rows = architecture_threshold_report(model, target_k=target_k)

    loaded = load_from_disk(str(val_data_path))
    if hasattr(loaded, "column_names"):
        val_ds = loaded
    elif "validation" in loaded:
        val_ds = loaded["validation"]
    else:
        val_ds = list(loaded.values())[0]

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    val_batches = calibration_batches(
        val_ds,
        collator,
        batch_size=max(1, int(batch_size)),
        num_batches=max(1, int(num_batches)),
        device=dev,
    )
    emp_rows = empirical_logit_report(
        model, val_batches, target_k=target_k, device=dev, max_batches=num_batches
    )

    if verbose:
        print("\nArchitecture formula  G = sigma_L * Phi^-1(1 - k*/E_l):")
        for r in arch_rows:
            print(
                f"  layer {r['layer']}: d={r['d']} E_l={r['E_l']} k*={r['k_star']:g}  "
                f"sigma_w={r['sigma_w']:.5f}  sigma_L={r['sigma_L']:.4f}  "
                f"Phi^-1={r['phi_inv']:.4f}  G={r['G_logit']:.4f}  tau={r['tau_prob']:.4f}  "
                f"current_tau={r['current_tau_prob']:.4f}"
            )
        print("\nEmpirical logits from validation batches:")
        for r in emp_rows:
            print(
                f"  layer {r['layer']}: E_l={r['E_l']} k*={r['k_star']:g}  "
                f"sigma_L_emp={r['sigma_L_emp']:.4f}  G_emp={r['G_emp']:.4f}  "
                f"tau_emp={r['tau_emp']:.4f}"
            )
        if not emp_rows:
            print("  (no empirical gate outputs captured)")

    return {
        "final_dir": str(final_dir),
        "target_k": float(target_k),
        "architecture": arch_rows,
        "empirical": emp_rows,
    }


__all__ = [
    "phi_inv",
    "architecture_threshold_seed",
    "architecture_threshold_report",
    "apply_architecture_thresholds",
    "empirical_logit_report",
    "report_trained_threshold_statistics",
]
