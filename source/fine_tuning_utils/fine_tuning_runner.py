"""Fine-tuning runner (fresh stage after pretraining compaction)."""
from __future__ import annotations

import inspect
import json
import math
import os
import warnings

import torch
from datasets import DatasetDict, load_from_disk
from transformers import (
    DataCollatorForLanguageModeling,
    GenerationConfig,
    Trainer,
    TrainingArguments,
)

from ..baseline_compat import enable_gradient_checkpointing
from ..checkpoint_metadata import model_metadata_json
from ..data_preprocessing import DEFAULT_FINE_PATH, DEFAULT_VAL_PATH
from ..deepseek_dynamics_routing.adaptive_tuning import AdaptiveExpertTuningCallback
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
)
from ..memory_utils import cleanup_trainer, clear_cached_data, relaunch_process
from ..precision_utils import (
    barrier,
    deepspeed_precision_block,
    detect_precision,
)
from .routing_metrics import active_parameter_summary, get_moe_layers
from ..deepseek_dynamics_routing.stage_utils import (
    apply_stage_boundary_compaction,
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
    NUM_EPOCHS_FT,
    OUTPUT_FT_BASELINE,
    OUTPUT_FT_DYNMOE_ROUTING,
    PER_DEVICE_BATCH,
    PRETRAINED_BASELINE,
    PRETRAINED_DYNMOE_ROUTING,
    SCHEDULE,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    world_size,
)
from .model_loading import load_model_and_tokenizer
from .monitoring import MoEMetricsCallback, ResourceMonitorCallback
from .save_model import save_finetuned_model
from .summarization import print_finetuning_summary

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_TRAINER_TAKES_PROCESSING_CLASS = (
    "processing_class" in inspect.signature(Trainer.__init__).parameters
)
_NO_DECAY_KEYWORDS = ("bias", "norm", "embed_tokens", "lm_head", "threshold")


class WarmupStepDecayScheduler(torch.optim.lr_scheduler.LambdaLR):
    """Linear warm-up followed by multiplicative decays at DECAY_FRACS."""

    def __init__(self, optimizer, warmup_steps, total_steps,
                 decay_fracs=(0.80, 0.90), decay_gamma=0.316, last_epoch=-1):
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        if self.warmup_steps >= self.total_steps:
            capped = max(1, self.total_steps // 10)
            print(
                f"[WarmupStepDecayScheduler] WARMUP_STEPS={self.warmup_steps} >= "
                f"planned steps ({self.total_steps}); capping at {capped}."
            )
            self.warmup_steps = capped
        self.decay_fracs = tuple(float(f) for f in decay_fracs)
        self.decay_gamma = float(decay_gamma)
        super().__init__(optimizer, self._lr_lambda, last_epoch=last_epoch)

    def _lr_lambda(self, step):
        if step < self.warmup_steps:
            return float(step) / max(1, self.warmup_steps)
        factor = 1.0
        for frac in self.decay_fracs:
            if step >= int(round(frac * self.total_steps)):
                factor *= self.decay_gamma
        return factor


def _build_param_groups(model, weight_decay):
    decay, no_decay, seen = [], [], set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if any(key in name.lower() for key in _NO_DECAY_KEYWORDS):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _hf_scheduler_type(schedule, warmup_steps):
    if schedule == "warmup_step_decay":
        return "constant"
    if schedule == "constant" and int(warmup_steps) <= 0:
        return "constant"
    return {
        "cosine": "cosine",
        "linear": "linear",
        "constant": "constant_with_warmup",
    }.get(schedule, schedule)


def _build_ds_config(per_device_batch, grad_accum, max_grad_norm, precision, world):
    config = {
        "train_batch_size": int(per_device_batch) * max(int(world), 1) * int(grad_accum),
        "train_micro_batch_size_per_gpu": int(per_device_batch),
        "gradient_accumulation_steps": int(grad_accum),
        "zero_optimization": {
            "stage": 2,
            "offload_optimizer": {"device": "cpu", "pin_memory": True},
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_bucket_size": 5e8,
            "allgather_bucket_size": 5e8,
        },
        "gradient_clipping": float(max_grad_norm),
        "steps_per_print": 10,
        "wall_clock_breakdown": False,
        "zero_allow_untested_optimizer": True,
    }
    config.update(deepspeed_precision_block(precision))
    return config


class UnifiedTrainer(Trainer):
    """HF Trainer with DeepSeekMoE optimizer groups and LR schedule."""

    def __init__(self, *args, schedule=SCHEDULE, decay_fracs=DECAY_FRACS,
                 decay_gamma=DECAY_GAMMA, warmup_steps=WARMUP_STEPS, **kwargs):
        self.schedule = str(schedule).lower()
        self.decay_fracs = tuple(float(f) for f in decay_fracs)
        self.decay_gamma = float(decay_gamma)
        self.planned_warmup_steps = int(warmup_steps)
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

    def create_scheduler(self, num_training_steps, optimizer=None):
        if getattr(self, "lr_scheduler", None) is not None:
            return self.lr_scheduler
        optimizer = optimizer or self.optimizer
        if self.schedule == "warmup_step_decay":
            self.lr_scheduler = WarmupStepDecayScheduler(
                optimizer,
                warmup_steps=int(self.args.get_warmup_steps(num_training_steps))
                if hasattr(self.args, "get_warmup_steps") else self.planned_warmup_steps,
                total_steps=num_training_steps,
                decay_fracs=self.decay_fracs,
                decay_gamma=self.decay_gamma,
            )
            return self.lr_scheduler
        return super().create_scheduler(num_training_steps, optimizer)


def _extract_dataset(dataset):
    if isinstance(dataset, DatasetDict):
        return dataset["train"] if "train" in dataset else dataset[list(dataset.keys())[0]]
    return dataset


def _calibration_initial_report(config, model):
    """Reconstruct initial baseline/DYNMoE parameter counts from the loaded model.

    Works for both uncompacted checkpoints and compacted DYNMoE checkpoints:
    pruned expert modules and their gate rows/thresholds are added back using
    the actual per-expert and per-row parameter shapes, so fine-tuning still
    reports the original nominal architecture counts.
    """
    total = int(sum(p.numel() for p in model.parameters()))
    moe_layers = get_moe_layers(model)
    if not moe_layers:
        return {}
    threshold_params = 0
    for module in model.modules():
        if hasattr(module, "thresholds") and torch.is_tensor(module.thresholds):
            threshold_params += int(module.thresholds.numel())
    nominal = int(
        getattr(config, "nominal_n_routed_experts", None)
        or getattr(config, "n_routed_experts", 64)
        or 64
    )
    missing_expert_params = 0
    missing_gate_rows = 0
    for layer in moe_layers:
        experts = getattr(layer, "experts", None)
        e_l = len(experts) if experts is not None else 0
        missing = max(0, nominal - e_l)
        if missing == 0 or e_l == 0:
            continue
        per_expert = int(sum(p.numel() for p in experts[0].parameters()))
        missing_expert_params += missing * per_expert
        gate = getattr(layer, "gate", None)
        proj = getattr(gate, "gate_proj", None)
        if proj is not None:
            row = int(proj.weight.shape[1])
            if getattr(proj, "bias", None) is not None:
                row += 1
            missing_gate_rows += missing * row
    # Initial DYNMoE has one threshold per nominal expert slot per MoE layer.
    # For a baseline checkpoint this adds all threshold parameters; for a
    # compacted DYNMoE checkpoint it adds only the pruned slots' thresholds.
    expected_thresholds = int(nominal) * len(moe_layers)
    missing_thresholds = max(0, expected_thresholds - int(threshold_params))
    baseline = total + missing_expert_params + missing_gate_rows - threshold_params
    dynmoe = total + missing_expert_params + missing_gate_rows + missing_thresholds
    return {
        "initial_baseline_params": int(baseline),
        "initial_dynmoe_params": int(dynmoe),
    }


def fine_tune_model(pretrained_path, output_dir, data_file_path=None, val_data_file_path=None, **kwargs):
    max_seq_len = int(kwargs.pop("MAX_SEQ_LEN", MAX_SEQ_LEN))
    per_device_batch = kwargs.pop("PER_DEVICE_BATCH", PER_DEVICE_BATCH)
    grad_accum = kwargs.pop("GRAD_ACCUM", GRAD_ACCUM)
    learning_rate = kwargs.pop("LEARNING_RATE", LEARNING_RATE)
    num_epochs = kwargs.pop("NUM_EPOCHS_FT", NUM_EPOCHS_FT)
    warmup_steps = kwargs.pop("WARMUP_STEPS", WARMUP_STEPS)
    weight_decay = kwargs.pop("WEIGHT_DECAY", WEIGHT_DECAY)
    early_stopping_patience = kwargs.pop("EARLY_STOPPING_PATIENCE", EARLY_STOPPING_PATIENCE)
    early_stopping_threshold = kwargs.pop("EARLY_STOPPING_THRESHOLD", EARLY_STOPPING_THRESHOLD)

    adam_beta1 = kwargs.pop("ADAM_BETA1", ADAM_BETA1)
    adam_beta2 = kwargs.pop("ADAM_BETA2", ADAM_BETA2)
    adam_eps = kwargs.pop("ADAM_EPS", ADAM_EPS)
    max_grad_norm = kwargs.pop("MAX_GRAD_NORM", MAX_GRAD_NORM)

    schedule = str(kwargs.pop("SCHEDULE", SCHEDULE)).strip().lower()
    decay_fracs = tuple(kwargs.pop("DECAY_FRACS", DECAY_FRACS))
    decay_gamma = float(kwargs.pop("DECAY_GAMMA", DECAY_GAMMA))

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

    ds_config = kwargs.pop("ds_config", None)
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_env = int(os.environ.get("WORLD_SIZE", "1") or 1)
    if 0 <= local_rank < torch.cuda.device_count():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    precision = detect_precision(device)
    print(
        f"Precision: {precision['name']} (capability={precision['capability']}, "
        f"bf16={precision['bf16']}, fp16={precision['fp16']})"
    )

    if ds_config is None:
        ds_config = _build_ds_config(
            per_device_batch, grad_accum, max_grad_norm, precision, world_env
        )
    elif isinstance(ds_config, (str, os.PathLike)):
        with open(ds_config, "r", encoding="utf-8") as handle:
            ds_config = json.load(handle)
    else:
        ds_config = dict(ds_config)
    for key in ("bf16", "fp16"):
        ds_config.pop(key, None)
    ds_config.update(deepspeed_precision_block(precision))
    ds_config["gradient_clipping"] = float(max_grad_norm)

    print(f"Loading pretrained model from {pretrained_path} ...")
    # Metadata is read before constructing layers; compacted DYNMoE is built
    # with its exact per-layer E_l, never as a 64-expert model first.
    model, tokenizer = load_model_and_tokenizer(pretrained_path, device=device, training=True)
    model = model.to(device)

    finetune_path = data_file_path if data_file_path is not None else DEFAULT_FINE_PATH
    val_path = val_data_file_path if val_data_file_path is not None else DEFAULT_VAL_PATH
    print(f"Loading pre-tokenised train dataset from {finetune_path} ...")
    finetune_dataset = _extract_dataset(load_from_disk(finetune_path))
    print(f"Loading pre-tokenised validation dataset from {val_path} ...")
    val_dataset = _extract_dataset(load_from_disk(val_path))

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False, pad_to_multiple_of=8
    )
    model.config.use_cache = False
    # Identical activation-memory setting for baseline and DYNMoE.  Sets the
    # HF flag and the backbone flag actually read by DeepseekModel.forward,
    # and guarantees the original baseline has _gradient_checkpointing_func.
    model.config.gradient_checkpointing = True
    enable_gradient_checkpointing(model)
    model.train()
    if getattr(model, "generation_config", None) is None:
        model.generation_config = GenerationConfig.from_model_config(model.config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    per_layer_e = [len(l.experts) for l in get_moe_layers(model)]
    print("\nModel Summary:")
    print(f"  Total parameters     : {total_params:,}")
    print(f"  Trainable parameters : {trainable_params:,}")
    print(f"  Per-layer E_l        : {per_layer_e}")
    print(f"  Model architecture:\n{model}\n")

    os.makedirs(output_dir, exist_ok=True)
    ds_config_path = os.path.join(output_dir, "ds_config_finetune.json")
    with open(ds_config_path, "w", encoding="utf-8") as handle:
        json.dump(ds_config, handle, indent=2)
    print(f"Using DeepSpeed config at {ds_config_path}")

    resource_monitor = ResourceMonitorCallback(
        max_seq_len=max_seq_len, per_device_batch=per_device_batch, grad_accum=grad_accum
    )
    moemetrics_callback = MoEMetricsCallback(
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        early_stop_patience=early_stopping_patience,
        early_stop_threshold=early_stopping_threshold,
        max_seq_len=max_seq_len,
        per_device_batch=per_device_batch,
        grad_accum=grad_accum,
    )
    moemetrics_callback.initial_parameter_report = _calibration_initial_report(model.config, model)
    callbacks = [resource_monitor, moemetrics_callback]
    is_dynmoe = any(
        hasattr(getattr(layer, "gate", None), "thresholds")
        for layer in get_moe_layers(model)
    )
    adaptive_callback = None
    if is_dynmoe:
        adaptive_callback = AdaptiveExpertTuningCallback(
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
            max_active_k=int(getattr(model.config, "max_active_k", 6)),
        )
        callbacks.append(adaptive_callback)
        print("AdaptiveExpertTuningCallback enabled during fine-tuning "
              "(audits/bias updates; compaction only at the stage boundary).")
    else:
        print("Adaptive expert tuning disabled for the fixed-Top-K baseline.")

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
        lr_scheduler_type=_hf_scheduler_type(schedule, warmup_steps),
        adam_beta1=adam_beta1,
        adam_beta2=adam_beta2,
        adam_epsilon=adam_eps,
        fp16=bool(precision["fp16"]),
        bf16=bool(precision["bf16"]),
        bf16_full_eval=False,
        fp16_full_eval=False,
        half_precision_backend="auto",
        logging_steps=10,
        save_strategy="no",
        load_best_model_at_end=False,
        report_to="none",
        deepspeed=ds_config,
        ddp_find_unused_parameters=False if world_env > 1 else None,
        gradient_checkpointing=True,
        dataloader_num_workers=2,
        remove_unused_columns=True,
        optim="adamw_torch",
        logging_dir=os.path.join(output_dir, "logs"),
        seed=42,
        save_only_model=True,
    )
    # MoEMetricsCallback performs the single validation pass; disable Trainer's
    # own evaluation pass on every supported transformers version.
    _ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in _ta_params:
        training_args_kwargs["eval_strategy"] = "no"
    elif "evaluation_strategy" in _ta_params:
        training_args_kwargs["evaluation_strategy"] = "no"
    training_args = TrainingArguments(**training_args_kwargs)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=finetune_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
        schedule=schedule,
        decay_fracs=decay_fracs,
        decay_gamma=decay_gamma,
        warmup_steps=warmup_steps,
    )
    if _TRAINER_TAKES_PROCESSING_CLASS:
        trainer = UnifiedTrainer(processing_class=tokenizer, **trainer_kwargs)
    else:
        trainer = UnifiedTrainer(tokenizer=tokenizer, **trainer_kwargs)

    print("\nStarting fine-tuning on finetune_dataset...")
    train_result = trainer.train()
    print("\nFine-tuning finished.")

    # Hard pruning is applied only here, after trainer.train() has returned.
    compaction_report, calib = apply_stage_boundary_compaction(
        trainer.model,
        adaptive_callback,
        moemetrics_callback,
        finetune_dataset,
        data_collator,
        per_device_batch,
        output_dir,
    )

    # Save compacted fine-tuned model on rank 0 with barrier.
    unwrapped = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    save_finetuned_model(trainer, output_dir, metadata=model_metadata_json(unwrapped))

    # Final summary consistent with the saved compacted model.
    history = moemetrics_callback.metrics_history or []
    last = history[-1] if history else {}
    n_moe_layers = len(get_moe_layers(unwrapped))
    avg_k = measured_k_per_layer(calib, n_moe_layers)
    if not avg_k:
        avg_k = last.get("avg_k_per_layer")
    if not avg_k:
        avg_k = [float(last.get("avg_k_l", 0.0) or 0.0)] * n_moe_layers
    counts = getattr(moemetrics_callback, "global_layer_counts", None)
    summary = active_parameter_summary(
        unwrapped, avg_k_per_layer=avg_k, counts_per_layer=counts
    )
    summary["avg_k_per_layer"] = list(avg_k)
    summary["experts_per_layer"] = [len(l.experts) for l in get_moe_layers(unwrapped)]
    moemetrics_callback.final_model_summary = summary
    try:
        moemetrics_callback.save(training_args, trainer.state)
    except Exception:
        pass

    if getattr(trainer, "is_world_process_zero", lambda: True)():
        print_finetuning_summary(trainer, resource_monitor, moemetrics_callback, train_result)
    return trainer


def run_fine_tuning(pretrained_path, output_dir, data_file_path=None, val_data_file_path=None, **kwargs):
    print("=" * 60)
    print(f"FINE-TUNING from {pretrained_path}")
    print("=" * 60)
    relaunch_command = kwargs.pop(
        "RELAUNCH_COMMAND",
        os.environ.get("DEEPSEEK_NEXT_STAGE_COMMAND"),
    )
    trainer = fine_tune_model(
        pretrained_path, output_dir,
        data_file_path=data_file_path, val_data_file_path=val_data_file_path,
        **kwargs,
    )
    cleanup_trainer(trainer)
    clear_cached_data()
    relaunch_process(relaunch_command)
    return trainer
