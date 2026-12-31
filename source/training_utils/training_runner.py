"""Pretraining runner for baseline Top-K and DYNMoE models.

Fixed from the original:
* no ``CUDA_VISIBLE_DEVICES`` override;
* pre-tokenised Arrow datasets, memory-mapped and loaded once;
* original DeepSeekMoE tokenizer with a distinct pad token (fixed in
  preprocessing.py) and standard ``DataCollatorForLanguageModeling``;
* BF16 on A100 / FP16 with dynamic loss scaling on T4, consistently applied
  to TrainingArguments and DeepSpeed;
* rank-0 checkpoint saves with barrier;
* empirical threshold calibration on real batches;
* an auditable hard-pruning plan during training and physical compaction only
  at the clean stage boundary, followed by a checkpoint save.  The caller is
  expected to launch the next stage (fine-tuning) in a fresh process.
"""
from __future__ import annotations

import gc
import inspect
import json
import math
import os
import random
import sys
import warnings

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    GenerationConfig,
    Trainer,
    TrainingArguments,
)
from transformers.generation.utils import GenerationMixin

from ..baseline_compat import (
    DeepseekForCausalLM as BaselineModel,
    enable_gradient_checkpointing,
)
from ..checkpoint_metadata import (
    model_metadata_json,
    save_model_and_tokenizer_rank0,
)
from ..data_preprocessing.config import DEFAULT_TOKENIZER_PATH
from ..data_preprocessing.preprocessing import ensure_distinct_pad_token
from ..deepseek_baseline.config import DeepseekConfig as BaselineConfig
from ..deepseek_dynamics_routing.adaptive_tuning import AdaptiveExpertTuningCallback as DynmoeRoutingCallback
from ..deepseek_dynamics_routing.config import (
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
    DeepseekConfig as DynmoeConfig,
)
from ..deepseek_dynamics_routing.model import (
    calibrate_model_thresholds,
    DeepseekForCausalLM as DynmoeModel,
)
from ..memory_utils import cleanup_trainer, clear_cached_data, relaunch_process
from ..precision_utils import (
    barrier,
    deepspeed_precision_block,
    detect_precision,
    distributed_info,
    is_rank_zero,
)
from .routing_metrics import active_parameter_summary, get_moe_layers
from ..deepseek_dynamics_routing.stage_utils import (
    apply_stage_boundary_compaction,
    calibration_batches,
    measured_k_per_layer,
)
from .config import (
    ADAM_BETA1,
    ADAM_BETA2,
    ADAM_EPS,
    DECAY_FRACS,
    DECAY_GAMMA,
    EARLY_STOPPING_PATIENCE,
    EARLY_STOPPING_THRESHOLD,
    GRAD_ACCUM,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MAX_SEQ_LEN,
    NUM_EPOCHS,
    OUTPUT_BASELINE,
    OUTPUT_DEEPSEEK_DYNMOE,
    PER_DEVICE_BATCH,
    SCHEDULE,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    world_size,
)
from .monitoring import MoEMetricsCallback, ResourceMonitorCallback
from .save_model import save_model_and_tokenizer
from .summarization import print_training_summary

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

_TRAINER_TAKES_PROCESSING_CLASS = (
    "processing_class" in inspect.signature(Trainer.__init__).parameters
)

VALID_SCHEDULES = (
    "warmup_step_decay",
    "linear", "cosine", "cosine_with_restarts", "cosine_with_min_lr",
    "polynomial", "constant", "constant_with_warmup",
    "reduce_lr_on_plateau", "warmup_stable_decay",
)
NO_DECAY_KEYWORDS = ("bias", "norm", "embed_tokens", "lm_head", "threshold")


def _build_ds_config(per_device_batch, grad_accum, precision):
    """ZeRO-2 config with precision selected from the actual GPU."""
    config = {
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "gradient_accumulation_steps": "auto",
        "zero_optimization": {
            "stage": 2,
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_scatter": True,
            "reduce_bucket_size": "auto",
            "allgather_bucket_size": "auto",
        },
        "gradient_clipping": "auto",
        "prescale_gradients": False,
        "wall_clock_breakdown": False,
        "steps_per_print": 10,
        "dump_state": False,
        "zero_allow_untested_optimizer": True,
    }
    config.update(deepspeed_precision_block(precision))
    return config


def _build_param_groups(model, weight_decay):
    """Decay matmul weights only. Trainable thresholds are explicitly no-decay."""
    decay, no_decay, seen = [], [], set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if any(key in name.lower() for key in NO_DECAY_KEYWORDS):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class DeepSeekMoETrainer(Trainer):
    """AdamW + DeepSeekMoE warm-up/step-decay schedule."""

    def __init__(self, *args, schedule=SCHEDULE, decay_fracs=DECAY_FRACS,
                 decay_gamma=DECAY_GAMMA, **kwargs):
        fracs = tuple(sorted(float(f) for f in decay_fracs))
        if not fracs or any(not 0.0 < f < 1.0 for f in fracs):
            raise ValueError(f"DECAY_FRACS must be fractions in (0, 1); got {decay_fracs}")
        if float(decay_gamma) <= 0.0:
            raise ValueError(f"DECAY_GAMMA must be > 0; got {decay_gamma}")
        self.schedule = str(schedule).lower()
        self.decay_fracs = fracs
        self.decay_gamma = float(decay_gamma)
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if getattr(self, "optimizer", None) is not None:
            return self.optimizer
        optim_name = getattr(self.args.optim, "value", self.args.optim)
        if optim_name != "adamw_torch":
            return super().create_optimizer()
        self.optimizer = torch.optim.AdamW(
            _build_param_groups(self.model, self.args.weight_decay),
            lr=self.args.learning_rate,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )
        return self.optimizer

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        if getattr(self, "lr_scheduler", None) is not None:
            return self.lr_scheduler
        if num_training_steps <= 0:
            raise ValueError(f"num_training_steps must be > 0; got {num_training_steps}")
        optimizer = optimizer or self.optimizer
        if self.schedule != "warmup_step_decay":
            self.lr_scheduler = super().create_scheduler(num_training_steps, optimizer)
            return self.lr_scheduler
        warmup = int(self.args.get_warmup_steps(num_training_steps))
        warmup = max(1, min(warmup, max(1, num_training_steps - 1)))
        milestones = [math.floor(f * num_training_steps) for f in self.decay_fracs]

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            factor = 1.0
            for milestone in milestones:
                if step >= milestone:
                    factor *= self.decay_gamma
            return factor

        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return self.lr_scheduler


def _class_uses_dynmoe(cls):
    if "DynMoE" in cls.__name__ or "dynmoe" in cls.__name__.lower():
        return True
    names = ("OptimizedDeepSeekMoE", "FusedMoEGate")
    mod = sys.modules.get(getattr(cls, "__module__", None))
    if mod is not None and any(hasattr(mod, n) for n in names):
        return True
    return any(n in globals() for n in names)


def _prepare_data(
    data_file_path: str,
    val_data_file_path: str = None,
    model_class=None,
    tokenizer_name: str = None,
    split_ratio: float = 0.8,
    random_seed: int = 42,
    max_seq_len: int = MAX_SEQ_LEN,
):
    """Return (tokenizer, tokenized_datasets, DataCollatorForLanguageModeling).

    Tokenised Arrow files are loaded through ``load_from_disk`` (memory-mapped
    by Arrow) independently on each rank; no rank tokenises raw text.  If a
    raw-text path is supplied, only rank 0 tokenises once and saves an Arrow
    cache, then every rank loads the cache.

    Both baseline and DYNMoE use the original DeepSeekMoE tokenizer.  Its pad
    token is made distinct from EOS in preprocessing.py, which keeps
    ``DataCollatorForLanguageModeling`` from masking real EOS labels.
    """
    if tokenizer_name is None:
        local_config = os.path.join(DEFAULT_TOKENIZER_PATH, "tokenizer_config.json")
        tokenizer_name = (
            DEFAULT_TOKENIZER_PATH
            if os.path.exists(local_config)
            else "deepseek-ai/deepseek-moe-16b-base"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name, trust_remote_code=True, use_fast=True,
    )
    if ensure_distinct_pad_token(tokenizer) and tokenizer_name == DEFAULT_TOKENIZER_PATH:
        try:
            os.makedirs(DEFAULT_TOKENIZER_PATH, exist_ok=True)
            tokenizer.save_pretrained(DEFAULT_TOKENIZER_PATH)
        except OSError:
            pass

    def _load_arrow(train_path, val_path=None):
        train = load_from_disk(train_path)
        if isinstance(train, DatasetDict):
            train_ds = train["train"]
            val_ds = train.get("validation") or train.get("test")
        else:
            train_ds = train
            val_ds = None
        if val_path and os.path.isdir(val_path):
            loaded_val = load_from_disk(val_path)
            val_ds = loaded_val["validation"] if isinstance(loaded_val, DatasetDict) and "validation" in loaded_val else loaded_val
        if val_ds is None:
            derived = train_path.replace("_train", "_val")
            if os.path.isdir(derived):
                loaded_val = load_from_disk(derived)
                val_ds = loaded_val["validation"] if isinstance(loaded_val, DatasetDict) and "validation" in loaded_val else loaded_val
        if val_ds is None:
            raise ValueError(
                f"Could not locate validation dataset for {train_path}. Pass val_data_file_path."
            )
        if "input_ids" not in train_ds.column_names:
            raise ValueError(
                f"{train_path} is not tokenised (missing 'input_ids'). "
                "Run the preprocessing/pre-tokenisation step first."
            )
        return DatasetDict({"train": train_ds, "validation": val_ds})

    if os.path.isdir(data_file_path):
        tokenized_datasets = _load_arrow(data_file_path, val_data_file_path)
    else:
        # Raw text: tokenise ONCE on rank 0, save Arrow cache, barrier, then
        # let every rank memory-map it.  This replaces per-rank tokenisation.
        cache_dir = data_file_path + f".arrow_cache_len{int(max_seq_len)}"
        inited, rank, _, _ = distributed_info()
        if not os.path.isdir(cache_dir):
            if inited and rank != 0:
                barrier()
            else:
                with open(data_file_path, "r", encoding="utf-8") as handle:
                    lines = [line.strip() for line in handle if line.strip()]
                if not lines:
                    raise ValueError(f"No data found in {data_file_path}")
                rng = random.Random(random_seed)
                rng.shuffle(lines)
                split_idx = int(len(lines) * split_ratio)
                datasets = DatasetDict({
                    "train": Dataset.from_dict({"text": lines[:split_idx]}),
                    "validation": Dataset.from_dict({"text": lines[split_idx:]}),
                })

                def tokenize_function(examples):
                    return tokenizer(
                        examples["text"], truncation=True,
                        max_length=max_seq_len, padding=False,
                        return_attention_mask=True,
                    )

                tokenized = datasets.map(
                    tokenize_function, batched=True, remove_columns=["text"],
                    num_proc=1, desc="Tokenizing datasets once",
                )
                tokenized.save_to_disk(cache_dir)
                if inited:
                    barrier()
        elif inited:
            pass
        tokenized_datasets = _load_arrow(cache_dir)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False, pad_to_multiple_of=8
    )
    return tokenizer, tokenized_datasets, data_collator


_NOMINAL_ARCHITECTURE = {
    "hidden_size": 512,
    "num_hidden_layers": 8,
    "intermediate_size": 2816,
    "moe_intermediate_size": 352,
    "n_routed_experts": 64,
    "n_shared_experts": 2,
    "num_experts_per_tok": 6,
    "max_active_k": 6,
}


def _assert_initial_architecture_parity(model, is_dynmoe: bool) -> None:
    """Fail fast when the initial baseline/DYNMoE blueprint drifts."""
    cfg = model.config
    for name, expected in _NOMINAL_ARCHITECTURE.items():
        actual = getattr(cfg, name, None)
        if actual is not None and int(actual) != int(expected):
            raise AssertionError(
                f"Initial architecture mismatch for {name}: {actual} != {expected}"
            )
    moe_layers = get_moe_layers(model)
    nominal = int(getattr(cfg, "nominal_n_routed_experts", 64) or 64)
    hidden = int(getattr(cfg, "hidden_size", 0) or 0)
    moe_inter = int(getattr(cfg, "moe_intermediate_size", 0) or 0)
    n_shared = int(getattr(cfg, "n_shared_experts", 0) or 0)
    if not moe_layers:
        raise AssertionError("No MoE layers found in initial model")
    for idx, layer in enumerate(moe_layers):
        if len(layer.experts) != nominal:
            raise AssertionError(
                f"Initial E_l for MoE layer {idx} is {len(layer.experts)}, expected {nominal}"
            )
        gate = getattr(layer, "gate", None)
        gate_out = getattr(getattr(gate, "gate_proj", None), "out_features", None)
        if gate_out is None and getattr(gate, "weight", None) is not None:
            gate_out = int(gate.weight.shape[0])
        if int(gate_out or 0) != nominal:
            raise AssertionError(
                f"MoE layer {idx} gate output dim {gate_out} != nominal {nominal}"
            )
        for expert in layer.experts:
            if int(expert.gate_proj.out_features) != moe_inter:
                raise AssertionError(
                    f"MoE layer {idx} expert intermediate width {expert.gate_proj.out_features} "
                    f"!= {moe_inter}"
                )
            if int(expert.down_proj.out_features) != hidden:
                raise AssertionError(
                    f"MoE layer {idx} expert output width {expert.down_proj.out_features} "
                    f"!= {hidden}"
                )
        shared = getattr(layer, "shared_experts", None)
        if n_shared > 0:
            expected_shared = moe_inter * n_shared
            if shared is None:
                raise AssertionError(f"MoE layer {idx} is missing shared_experts")
            if int(shared.gate_proj.out_features) != expected_shared:
                raise AssertionError(
                    f"MoE layer {idx} shared intermediate width {shared.gate_proj.out_features} "
                    f"!= {expected_shared}"
                )
        elif shared is not None:
            raise AssertionError(f"MoE layer {idx} unexpectedly has shared_experts")
    threshold_count = 0
    for module in model.modules():
        if hasattr(module, "thresholds") and torch.is_tensor(module.thresholds):
            threshold_count += int(module.thresholds.numel())
    if is_dynmoe:
        expected = nominal * len(moe_layers)
        if threshold_count != expected:
            raise AssertionError(
                f"Initial DYNMoE threshold count {threshold_count} != {expected}"
            )
    elif threshold_count != 0:
        raise AssertionError("Baseline model must not own trainable thresholds")


def _initial_parameter_report(model):
    """Report initial baseline and initial DYNMoE parameter counts separately."""
    total_params = int(sum(p.numel() for p in model.parameters()))
    threshold_params = 0
    for module in model.modules():
        if hasattr(module, "thresholds") and torch.is_tensor(module.thresholds):
            threshold_params += int(module.thresholds.numel())
    moe_layers = get_moe_layers(model)
    nominal_e = int(getattr(model.config, "nominal_n_routed_experts", 64) or 64)
    # At initialisation each MoE layer has E_l = nominal_e expert slots.
    initial_moe_layers = len(moe_layers)
    baseline_params = total_params - threshold_params
    # Initial DYNMoE adds one threshold per expert slot per MoE layer even when
    # the current run is the baseline model (which owns no thresholds).
    dynmoe_threshold_params = (
        threshold_params if threshold_params > 0 else initial_moe_layers * nominal_e
    )
    dynmoe_params = baseline_params + dynmoe_threshold_params
    return {
        "initial_baseline_params": int(baseline_params),
        "initial_dynmoe_params": int(dynmoe_params),
        "initial_threshold_params": int(threshold_params),
        "initial_dynmoe_threshold_params": int(dynmoe_threshold_params),
        "initial_moe_layers": int(initial_moe_layers),
        "nominal_experts_per_layer": nominal_e,
    }


def _final_model_summary(model, moemetrics_callback, calibration=None):
    unwrapped = model.module if hasattr(model, "module") else model
    history = getattr(moemetrics_callback, "metrics_history", None) or []
    last = history[-1] if history else {}
    n_moe_layers = len(get_moe_layers(unwrapped))
    avg_k = measured_k_per_layer(calibration, n_moe_layers)
    if not avg_k:
        avg_k = last.get("avg_k_per_layer")
    if not avg_k:
        k = float(last.get("avg_k_l", 0.0) or 0.0)
        avg_k = [k] * n_moe_layers
    # Use the actual routing fractions after compaction (sliced by
    # refresh_after_compaction); fall back to uniform only if unavailable.
    counts = getattr(moemetrics_callback, "global_layer_counts", None)
    summary = active_parameter_summary(
        unwrapped, avg_k_per_layer=avg_k, counts_per_layer=counts
    )
    summary["avg_k_per_layer"] = list(avg_k)
    summary["experts_per_layer"] = [len(l.experts) for l in get_moe_layers(unwrapped)]
    return summary


def _finalize_stage(trainer, output_dir, tokenizer, train_dataset, data_collator,
                    adaptive_callback, moemetrics_callback, per_device_batch):
    """Apply a pending prune plan at the clean boundary and save rank-0 ckpt."""
    model = getattr(trainer, "model", None)
    unwrapped = model.module if hasattr(model, "module") else model
    final_dir = os.path.join(output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)

    compaction_report, calib = apply_stage_boundary_compaction(
        model,
        adaptive_callback,
        moemetrics_callback,
        train_dataset,
        data_collator,
        per_device_batch,
        output_dir,
    )

    metadata = model_metadata_json(unwrapped)
    save_model_and_tokenizer_rank0(unwrapped, tokenizer, final_dir, metadata=metadata)
    # Keep the callback's summary consistent with the actually saved model.
    if moemetrics_callback is not None:
        moemetrics_callback.final_model_summary = _final_model_summary(
            unwrapped, moemetrics_callback, calibration=calib
        )
        try:
            moemetrics_callback.save(getattr(trainer, "args", None), getattr(trainer, "state", None))
        except Exception:
            pass
    return compaction_report


def train_model(
    ModelClass, ConfigClass, output_dir, is_dynmoe=False,
    tokenizer=None, tokenized_datasets=None, data_collator=None,
    data_file_path=None, val_data_file_path=None,
    tokenizer_name=None, split_ratio=0.9, random_seed=42,
    **kwargs,
):
    max_seq_len = kwargs.pop("MAX_SEQ_LEN", MAX_SEQ_LEN)
    per_device_batch = kwargs.pop("PER_DEVICE_BATCH", PER_DEVICE_BATCH)
    grad_accum = kwargs.pop("GRAD_ACCUM", GRAD_ACCUM)
    learning_rate = kwargs.pop("LEARNING_RATE", LEARNING_RATE)
    num_epochs = kwargs.pop("NUM_EPOCHS", NUM_EPOCHS)
    warmup_steps = kwargs.pop("WARMUP_STEPS", WARMUP_STEPS)
    weight_decay = kwargs.pop("WEIGHT_DECAY", WEIGHT_DECAY)
    early_stopping_patience = kwargs.pop("EARLY_STOPPING_PATIENCE", EARLY_STOPPING_PATIENCE)
    early_stopping_threshold = kwargs.pop("EARLY_STOPPING_THRESHOLD", EARLY_STOPPING_THRESHOLD)

    adam_beta1 = kwargs.pop("ADAM_BETA1", ADAM_BETA1)
    adam_beta2 = kwargs.pop("ADAM_BETA2", ADAM_BETA2)
    adam_eps = kwargs.pop("ADAM_EPS", ADAM_EPS)
    max_grad_norm = kwargs.pop("MAX_GRAD_NORM", MAX_GRAD_NORM)

    schedule = str(kwargs.pop("SCHEDULE", SCHEDULE)).lower()
    decay_fracs = kwargs.pop("DECAY_FRACS", DECAY_FRACS)
    decay_gamma = kwargs.pop("DECAY_GAMMA", DECAY_GAMMA)
    if schedule not in VALID_SCHEDULES:
        raise ValueError(f"SCHEDULE must be one of {VALID_SCHEDULES}; got {schedule!r}")

    audit_steps = kwargs.pop("AUDIT_STEPS", kwargs.pop("audit_steps", AUDIT_STEPS))
    prune_threshold = kwargs.pop(
        "PRUNE_THRESHOLD", kwargs.pop("prune_threshold", PRUNE_THRESHOLD)
    )
    prune_usage_fraction = kwargs.pop(
        "PRUNE_USAGE_FRACTION",
        kwargs.pop("prune_usage_fraction", PRUNE_USAGE_FRACTION),
    )
    prune_warmup_steps = kwargs.pop(
        "PRUNE_WARMUP_STEPS",
        kwargs.pop("prune_warmup_steps", PRUNE_WARMUP_STEPS),
    )
    prune_ema_decay = kwargs.pop(
        "PRUNE_EMA_DECAY", kwargs.pop("prune_ema_decay", PRUNE_EMA_DECAY)
    )
    prune_hysteresis = kwargs.pop(
        "PRUNE_HYSTERESIS", kwargs.pop("prune_hysteresis", PRUNE_HYSTERESIS)
    )
    prune_max_fraction = kwargs.pop(
        "PRUNE_MAX_FRACTION",
        kwargs.pop("prune_max_fraction", PRUNE_MAX_FRACTION),
    )
    min_active_experts = kwargs.pop(
        "MIN_ACTIVE_EXPERTS",
        kwargs.pop("min_active_experts", MIN_ACTIVE_EXPERTS),
    )
    bias_update_interval = kwargs.pop(
        "BIAS_UPDATE_INTERVAL",
        kwargs.pop("bias_update_interval", BIAS_UPDATE_INTERVAL),
    )
    clear_cache_every = kwargs.pop(
        "CLEAR_CACHE_EVERY", kwargs.pop("clear_cache_every", CLEAR_CACHE_EVERY)
    )

    min_routed = kwargs.pop(
        "MIN_ROUTED_EXPERTS", kwargs.pop("min_routed_experts", None)
    )
    if min_routed is not None:
        kwargs.setdefault("min_experts_per_layer", int(min_routed))

    ds_config = kwargs.pop("ds_config", None)
    model_config_kwargs = dict(kwargs)
    # Built into the config before layer construction so the backbone's
    # checkpointing flag is active from the first forward pass.
    model_config_kwargs.setdefault("gradient_checkpointing", True)

    if tokenizer is None or tokenized_datasets is None or data_collator is None:
        tokenizer, tokenized_datasets, data_collator = _prepare_data(
            data_file_path=data_file_path,
            val_data_file_path=val_data_file_path,
            model_class=ModelClass,
            tokenizer_name=tokenizer_name,
            split_ratio=split_ratio,
            random_seed=random_seed,
            max_seq_len=max_seq_len,
        )

    config = ConfigClass(**model_config_kwargs)
    config.pad_token_id = tokenizer.pad_token_id
    config.bos_token_id = tokenizer.bos_token_id
    config.eos_token_id = tokenizer.eos_token_id

    if not issubclass(ModelClass, GenerationMixin):
        ModelClass = type(
            ModelClass.__name__, (ModelClass, GenerationMixin),
            {"__module__": ModelClass.__module__},
        )
        print(f"Patched {ModelClass.__name__} with GenerationMixin.")

    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)

    model = ModelClass(config)
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False
    # Identical activation-memory setting for baseline and DYNMoE.  Sets the
    # HF flag and the backbone flag actually read by DeepseekModel.forward,
    # and guarantees the original baseline has _gradient_checkpointing_func.
    model.config.gradient_checkpointing = True
    enable_gradient_checkpointing(model)
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size_env = int(os.environ.get("WORLD_SIZE", 1))
    if local_rank >= 0 and world_size_env == 1:
        raise RuntimeError("LOCAL_RANK leaked from an old single-process launch")
    if 0 <= local_rank < torch.cuda.device_count():
        torch.cuda.set_device(local_rank)
        model = model.to(f"cuda:{local_rank}")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

    precision = detect_precision(device)
    print(
        f"Precision: {precision['name']} (capability={precision['capability']}, "
        f"bf16={precision['bf16']}, fp16={precision['fp16']})"
    )
    if ds_config is None:
        ds_config = _build_ds_config(per_device_batch, grad_accum, precision)
    elif isinstance(ds_config, (str, os.PathLike)):
        with open(ds_config, "r", encoding="utf-8") as handle:
            ds_config = json.load(handle)
    else:
        ds_config = dict(ds_config)
    # Ensure precision section matches the detected device.
    precision_block = deepspeed_precision_block(precision)
    for key in ("bf16", "fp16"):
        ds_config.pop(key, None)
    ds_config.update(precision_block)

    _assert_initial_architecture_parity(model, is_dynmoe=bool(is_dynmoe))
    initial_report = _initial_parameter_report(model)
    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    print("\nModel Summary:")
    print(f" Initial baseline parameters      : {initial_report['initial_baseline_params']:,}")
    print(f" Initial DYNMoE parameters        : {initial_report['initial_dynmoe_params']:,} "
          f"(includes {initial_report['initial_dynmoe_threshold_params']:,} thresholds)")
    print(f" Nominal expert slots per MoE layer: {initial_report['nominal_experts_per_layer']}")
    print(f" Total parameters (this model)    : {total_params:,}")
    print(f" Trainable parameters             : {trainable_params:,}")
    print(f" Model architecture  :\n{model}\n")

    # Empirical threshold calibration on real batches (never hard-coded in
    # logit or probability space).
    if is_dynmoe and hasattr(model, "model"):
        try:
            cfg = model.config
            batches = calibration_batches(
                tokenized_datasets["train"], data_collator,
                batch_size=max(1, int(per_device_batch)),
                num_batches=max(1, int(getattr(cfg, "calibration_batches", 16))),
                device=device,
            )
            calib = calibrate_model_thresholds(
                model, batches,
                target_k=float(getattr(cfg, "threshold_target_k", 3.0)),
                device=device,
                max_batches=len(batches),
            )
            print(f"Threshold calibration: {json.dumps(calib, default=float)}")
        except Exception as exc:
            print(f"[train_model] Threshold calibration failed: {exc}")

    training_args_kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=per_device_batch,
        per_device_eval_batch_size=per_device_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        max_grad_norm=max_grad_norm,
        adam_beta1=adam_beta1,
        adam_beta2=adam_beta2,
        adam_epsilon=adam_eps,
        lr_scheduler_type="constant" if schedule == "warmup_step_decay" else schedule,
        fp16=bool(precision["fp16"]),
        bf16=bool(precision["bf16"]),
        bf16_full_eval=False,
        fp16_full_eval=False,
        half_precision_backend="auto",
        logging_strategy="epoch",
        logging_first_step=False,
        save_strategy="no",
        save_only_model=True,
        load_best_model_at_end=False,
        report_to="none",
        deepspeed=ds_config,
        ddp_find_unused_parameters=False if world_size_env > 1 else None,
        gradient_checkpointing=True,
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        dataloader_prefetch_factor=2,
        remove_unused_columns=True,
        optim="adamw_torch",
        logging_dir=os.path.join(output_dir, "logs"),
        seed=42,
    )
    # MoEMetricsCallback performs the single sharded validation pass and
    # computes chunked eval loss itself.  Disable Trainer's own evaluation pass
    # so eval loss is not computed twice and full [B, L, V] logits are never
    # materialised for evaluation.
    _ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in _ta_params:
        training_args_kwargs["eval_strategy"] = "no"
    elif "evaluation_strategy" in _ta_params:
        training_args_kwargs["evaluation_strategy"] = "no"
    training_args = TrainingArguments(**training_args_kwargs)

    resource_monitor = ResourceMonitorCallback(
        max_seq_len=max_seq_len, per_device_batch=per_device_batch, grad_accum=grad_accum
    )
    moemetrics = MoEMetricsCallback(
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        early_stop_patience=early_stopping_patience,
        early_stop_threshold=early_stopping_threshold,
        max_seq_len=max_seq_len,
        per_device_batch=per_device_batch,
        grad_accum=grad_accum,
    )
    moemetrics.initial_parameter_report = initial_report
    callbacks = [resource_monitor, moemetrics]

    adaptive_callback = None
    if is_dynmoe:
        adaptive_callback = DynmoeRoutingCallback(
            audit_steps=audit_steps,
            prune_threshold=prune_threshold,
            prune_usage_fraction=prune_usage_fraction,
            min_active_experts=min_active_experts,
            bias_update_interval=bias_update_interval,
            clear_cache_every=clear_cache_every,
            prune_warmup_steps=prune_warmup_steps,
            prune_ema_decay=prune_ema_decay,
            prune_hysteresis=prune_hysteresis,
            prune_max_fraction=prune_max_fraction,
            max_active_k=int(getattr(config, "max_active_k", 6)),
        )
        callbacks.append(adaptive_callback)
        print("AdaptiveExpertTuningCallback enabled (stage-boundary hard pruning).")
    else:
        print("Adaptive expert tuning disabled for this run.")

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=data_collator,
        callbacks=callbacks,
        schedule=schedule,
        decay_fracs=decay_fracs,
        decay_gamma=decay_gamma,
    )
    if _TRAINER_TAKES_PROCESSING_CLASS:
        trainer = DeepSeekMoETrainer(processing_class=tokenizer, **trainer_kwargs)
    else:
        trainer = DeepSeekMoETrainer(tokenizer=tokenizer, **trainer_kwargs)

    print("Starting training...")
    train_result = trainer.train()
    trainer._revised_train_result = train_result
    trainer._revised_context = {
        "tokenizer": tokenizer,
        "train_dataset": tokenized_datasets["train"],
        "data_collator": data_collator,
        "adaptive_callback": adaptive_callback,
        "moemetrics": moemetrics,
        "resource_monitor": resource_monitor,
        "per_device_batch": per_device_batch,
    }
    return trainer


def run_training(
    ModelClass, ConfigClass, output_dir, is_dynmoe=False,
    tokenizer=None, tokenized_datasets=None, data_collator=None,
    data_file_path=None, val_data_file_path=None,
    tokenizer_name=None, split_ratio=0.9, random_seed=42,
    **kwargs,
):
    print("=" * 60)
    print(f"TRAINING {ModelClass.__name__}")
    print("=" * 60)
    relaunch_command = kwargs.pop(
        "RELAUNCH_COMMAND",
        os.environ.get("DEEPSEEK_NEXT_STAGE_COMMAND"),
    )

    trainer = train_model(
        ModelClass, ConfigClass, output_dir, is_dynmoe,
        tokenizer=tokenizer, tokenized_datasets=tokenized_datasets,
        data_collator=data_collator, data_file_path=data_file_path,
        val_data_file_path=val_data_file_path, tokenizer_name=tokenizer_name,
        split_ratio=split_ratio, random_seed=random_seed, **kwargs,
    )
    ctx = getattr(trainer, "_revised_context", {})
    _finalize_stage(
        trainer, output_dir,
        tokenizer=ctx.get("tokenizer"),
        train_dataset=ctx.get("train_dataset"),
        data_collator=ctx.get("data_collator"),
        adaptive_callback=ctx.get("adaptive_callback"),
        moemetrics_callback=ctx.get("moemetrics"),
        per_device_batch=ctx.get("per_device_batch", PER_DEVICE_BATCH),
    )
    if is_rank_zero():
        print_training_summary(
            ctx.get("resource_monitor"), ctx.get("moemetrics"),
            getattr(trainer, "_revised_train_result", None),
        )

    cleanup_trainer(trainer)
    clear_cached_data()
    relaunch_process(relaunch_command)
    return trainer
