"""Configuration for DYNMoE-enhanced DeepSeekMoE (hard-pruning revision)."""
from __future__ import annotations

import math
from typing import List, Optional

from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)

# ---------------------------------------------------------------------------
# Adaptive tuning / hard-pruning defaults
# ---------------------------------------------------------------------------
AUDIT_STEPS = 200                 # audit cadence once pruning warm-up is reached
PRUNE_WARMUP_STEPS = 1000         # wait for routing to stabilise before auditing
PRUNE_USAGE_FRACTION = 0.40       # persistent relative usage below 40% of uniform
PRUNE_THRESHOLD = PRUNE_USAGE_FRACTION  # backwards-compatible alias
PRUNE_EMA_DECAY = 0.95
PRUNE_HYSTERESIS = 2              # consecutive low-usage audits before pruning
PRUNE_MAX_FRACTION = 0.25         # prune at most this fraction of E_l per event
MIN_ACTIVE_EXPERTS = 6            # floor; must be >= max_active_k
MIN_EXPERTS_PER_LAYER = MIN_ACTIVE_EXPERTS

BIAS_UPDATE_INTERVAL = 10         # loss-free bias update cadence
CLEAR_CACHE_EVERY = 200           # retained for API compatibility; NOT used for empty_cache

# ---------------------------------------------------------------------------
# Routing defaults
# ---------------------------------------------------------------------------
MAX_ROUTED_EXPERTS = 64
MIN_ROUTED_EXPERTS = MIN_EXPERTS_PER_LAYER
MAX_ACTIVE_K = 6
MIN_ACTIVE_K = 1

# Canonical threshold parameterisation:
#   p_i = sigmoid(gate_logit_i + expert_bias_i)
#   tau_i = sigmoid(thresholds_i)
# The raw threshold parameters are compared in probability space after sigmoid.
# They are initialised at 0.0 (p=0.5) and calibrated empirically on real batches
# to target mean active k in the requested range.  No 9.85/10.85 hard-coding.
THRESHOLD_TARGET_K = 3.0
CALIBRATION_BATCHES = 16
DYNMOE_THRESHOLD_INIT = 0.0
BIAS_UPDATE_RATE = 0.001

DEEPSEEK_PRETRAINED_CONFIG_ARCHIVE_MAP = {}


class DeepseekConfig(PretrainedConfig):
    """Configuration for a DeepSeekMoE model using DYNMoE Top-Any gating.

    Nominal architecture defaults are fixed at the research configuration:
    hidden_size=512, 8 layers, dense intermediate_size=2816,
    moe_intermediate_size=352, 64 routed-expert slots, 2 shared experts and
    baseline k=6.  After hard pruning, ``experts_per_layer`` stores the exact
    surviving count for every layer while ``n_routed_experts`` remains the
    nominal 64-slot value.
    """

    model_type = "deepseek"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=102400,
        hidden_size=512,
        intermediate_size=2816,
        moe_intermediate_size=352,
        num_hidden_layers=8,
        num_attention_heads=32,
        num_key_value_heads=32,
        # DeepSeekMoE routing
        n_shared_experts=2,
        n_routed_experts=MAX_ROUTED_EXPERTS,
        nominal_n_routed_experts=MAX_ROUTED_EXPERTS,
        max_active_k=MAX_ACTIVE_K,
        min_active_k=MIN_ACTIVE_K,
        num_experts_per_tok=MAX_ACTIVE_K,
        moe_layer_freq=1,
        first_k_dense_replace=0,
        norm_topk_prob=False,
        scoring_func="sigmoid",
        aux_loss_alpha=0.01,
        seq_aux=True,
        # threshold / bias tuning
        router_bias_update_rate=BIAS_UPDATE_RATE,
        router_sync_interval=1,
        threshold_init=DYNMOE_THRESHOLD_INIT,
        threshold_space="sigmoid_probability",
        threshold_target_k=THRESHOLD_TARGET_K,
        calibration_batches=CALIBRATION_BATCHES,
        # hard-pruning policy
        prune_warmup_steps=PRUNE_WARMUP_STEPS,
        audit_steps=AUDIT_STEPS,
        prune_usage_fraction=PRUNE_USAGE_FRACTION,
        prune_ema_decay=PRUNE_EMA_DECAY,
        prune_hysteresis=PRUNE_HYSTERESIS,
        prune_max_fraction=PRUNE_MAX_FRACTION,
        min_experts_per_layer=MIN_EXPERTS_PER_LAYER,
        # compaction metadata (metadata only; never weight tensors)
        experts_per_layer=None,
        active_expert_ids=None,
        old_to_new=None,
        compaction_count=0,
        model_format="deepseek_dynmoe",
        model_format_version=1,
        # chunked LM-head loss during training (avoids [B, L, V] logits)
        chunked_lm_loss=True,
        loss_chunk_size=256,
        # architecture / precision
        hidden_act="silu",
        max_position_embeddings=2048,
        initializer_range=0.018,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        pretraining_tp=1,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        gradient_checkpointing=False,
        routing_type="dynmoe",
        **kwargs,
    ):
        self.max_routed_experts = MAX_ROUTED_EXPERTS
        self.min_routed_experts = MIN_EXPERTS_PER_LAYER
        self.nominal_n_routed_experts = int(nominal_n_routed_experts or MAX_ROUTED_EXPERTS)

        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = int(n_routed_experts)  # nominal slot count
        self.moe_intermediate_size = moe_intermediate_size
        self.max_active_k = int(max_active_k)
        self.min_active_k = int(min_active_k)
        self.num_experts_per_tok = int(num_experts_per_tok) if num_experts_per_tok is not None else None
        self.moe_layer_freq = int(moe_layer_freq)
        self.first_k_dense_replace = int(first_k_dense_replace)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.scoring_func = scoring_func
        self.aux_loss_alpha = float(aux_loss_alpha)
        self.seq_aux = bool(seq_aux)

        self.router_bias_update_rate = float(router_bias_update_rate)
        self.router_sync_interval = int(router_sync_interval)
        self.threshold_init = float(threshold_init)
        self.threshold_space = str(threshold_space)
        self.threshold_target_k = float(threshold_target_k)
        self.calibration_batches = int(calibration_batches)

        self.prune_warmup_steps = int(prune_warmup_steps)
        self.audit_steps = int(audit_steps)
        self.prune_usage_fraction = float(prune_usage_fraction)
        self.prune_ema_decay = float(prune_ema_decay)
        self.prune_hysteresis = int(prune_hysteresis)
        self.prune_max_fraction = float(prune_max_fraction)
        self.min_experts_per_layer = int(min_experts_per_layer)

        self.experts_per_layer = list(experts_per_layer) if experts_per_layer is not None else None
        self.active_expert_ids = active_expert_ids
        self.old_to_new = old_to_new
        self.compaction_count = int(compaction_count or 0)
        self.model_format = str(model_format)
        self.model_format_version = int(model_format_version)

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = int(num_key_value_heads)

        self.hidden_act = hidden_act
        self.initializer_range = float(initializer_range)
        self.rms_norm_eps = float(rms_norm_eps)
        self.pretraining_tp = int(pretraining_tp)
        self.use_cache = bool(use_cache)
        self.rope_theta = float(rope_theta)
        self.rope_scaling = rope_scaling
        self.attention_bias = bool(attention_bias)
        self.attention_dropout = float(attention_dropout)
        self.max_position_embeddings = int(max_position_embeddings)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.routing_type = str(routing_type)
        self.chunked_lm_loss = bool(chunked_lm_loss)
        self.loss_chunk_size = int(loss_chunk_size)

        self._attn_implementation = kwargs.get("_attn_implementation", "sdpa")

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self._rope_scaling_validation()

    # ------------------------------------------------------------------
    # Layer-aware expert counts
    # ------------------------------------------------------------------
    def moe_layer_indices(self) -> List[int]:
        indices = []
        for layer_idx in range(int(self.num_hidden_layers)):
            is_moe = (
                layer_idx >= int(self.first_k_dense_replace)
                and layer_idx % max(1, int(self.moe_layer_freq)) == 0
            )
            if is_moe:
                indices.append(layer_idx)
        return indices

    def get_experts_for_layer(self, layer_idx: int) -> int:
        """Return exact routed-expert count ``E_l`` for decoder layer ``layer_idx``."""
        epl = self.experts_per_layer
        if epl is None:
            return int(self.n_routed_experts)

        epl = list(epl)
        if len(epl) == int(self.num_hidden_layers):
            value = epl[int(layer_idx)]
            if value is not None and int(value) > 0:
                return int(value)
            return int(self.n_routed_experts)

        moe_indices = self.moe_layer_indices()
        if int(layer_idx) in moe_indices:
            pos = moe_indices.index(int(layer_idx))
            if pos < len(epl):
                return int(epl[pos])
        return int(self.n_routed_experts)

    def set_experts_per_layer(self, values: List[int]) -> None:
        """Persist a full per-decoder-layer list (0 for dense layers)."""
        if len(values) != int(self.num_hidden_layers):
            raise ValueError(
                f"experts_per_layer needs {self.num_hidden_layers} entries, got {len(values)}"
            )
        self.experts_per_layer = [int(v) for v in values]

    def _rope_scaling_validation(self):
        if self.rope_scaling is None:
            return
        if not isinstance(self.rope_scaling, dict) or len(self.rope_scaling) != 2:
            raise ValueError(
                "`rope_scaling` must be a dictionary with two fields (`type` and `factor`), "
                f"got {self.rope_scaling}"
            )
        rope_scaling_type = self.rope_scaling.get("type")
        rope_scaling_factor = self.rope_scaling.get("factor")
        if rope_scaling_type not in ["linear", "dynamic"]:
            raise ValueError(
                "`rope_scaling`'s type field must be one of ['linear', 'dynamic'], "
                f"got {rope_scaling_type}"
            )
        if not isinstance(rope_scaling_factor, (int, float)) or rope_scaling_factor <= 1.0:
            raise ValueError(
                f"`rope_scaling`'s factor field must be a float > 1, got {rope_scaling_factor}"
            )
