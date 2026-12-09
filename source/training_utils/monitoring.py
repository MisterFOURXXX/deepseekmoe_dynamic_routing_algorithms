import sys
sys.path.append("..")

import os
import json
import time
import threading
import subprocess
import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader
from transformers import TrainerCallback

from .config import (
    MAX_SEQ_LEN,
    PER_DEVICE_BATCH,
    GRAD_ACCUM,
    world_size,
)

_RESOURCE_METRICS_FILE = "resource_metrics.json"
_MOE_METRICS_FILE = "moe_metrics.json"


def _valid_seq_len(value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    if value <= 0 or value > 1_000_000:
        return None
    return value


def _resolve_max_seq_len(args=None, model=None, tokenizer=None, default=None):
    """
    Resolve the sequence length used by the current run.
    """
    candidates = [default]
    candidates.append(os.environ.get("MAX_SEQ_LEN"))

    if args is not None:
        for name in ("max_seq_length", "max_length", "seq_length", "model_max_length"):
            candidates.append(getattr(args, name, None))

    candidates.append(MAX_SEQ_LEN)

    if model is not None:
        config = getattr(model, "config", None)
        if config is not None:
            for name in (
                "max_position_embeddings",
                "max_sequence_length",
                "seq_length",
                "n_positions",
            ):
                candidates.append(getattr(config, name, None))

    if tokenizer is not None:
        candidates.append(getattr(tokenizer, "model_max_length", None))

    for value in candidates:
        resolved = _valid_seq_len(value)
        if resolved is not None:
            return resolved
    return 512


def _tokens_per_step(max_seq_len=None):
    """Tokens consumed by one optimizer step (padded length, i.e. an upper bound)."""
    seq_len = _valid_seq_len(max_seq_len)
    if seq_len is None:
        seq_len = _resolve_max_seq_len()

    return (
        int(PER_DEVICE_BATCH)
        * max(int(world_size), 1)
        * int(GRAD_ACCUM)
        * int(seq_len)
    )


def _steps_per_epoch(args, state):
    if state is None:
        return None
    max_steps = getattr(state, "max_steps", None)
    epochs = float(getattr(args, "num_train_epochs", 0) or 0)
    if max_steps is not None and float(max_steps) > 0 and epochs > 0:
        return float(max_steps) / epochs
    return None


def _is_main_process(args, state):
    if state is not None and getattr(state, "is_world_process_zero", True) is False:
        return False
    return int(getattr(args, "process_index", 0) or 0) == 0


def _distributed_world_size():
    """Number of ranks, or 1 when torch.distributed is not initialised."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size())
    except Exception:
        pass
    return 1


def _all_reduce_sum(tensor):
    """
    Sum ``tensor`` over all ranks. No-op when running on a single process, so
    the same callback works for one GPU and for N GPUs.
    """
    try:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return tensor
        if int(dist.get_world_size()) <= 1:
            return tensor

        work = tensor
        backend = str(dist.get_backend()).lower()
        if "nccl" in backend and not work.is_cuda:
            work = work.cuda()
        elif "gloo" in backend and work.is_cuda:
            work = work.cpu()

        dist.all_reduce(work, op=dist.ReduceOp.SUM)
        return work.to(tensor.device)
    except Exception:
        return tensor


def _write_monitoring_file(
    filename,
    metrics,
    args,
    state=None,
    max_seq_len=None,
    model=None,
    tokenizer=None,
):
    """Persist one metric list next to the checkpoint so it survives cleanup."""
    if args is None or not _is_main_process(args, state):
        return None

    output_dir = getattr(args, "output_dir", None)
    if not output_dir:
        return None

    os.makedirs(output_dir, exist_ok=True)

    resolved_max_seq_len = _resolve_max_seq_len(
        args=args,
        model=model,
        tokenizer=tokenizer,
        default=max_seq_len,
    )
    tokens_per_step = _tokens_per_step(resolved_max_seq_len)
    steps_per_epoch = _steps_per_epoch(args, state)

    payload = {
        "metrics": list(metrics or []),
        "max_seq_len": resolved_max_seq_len,
        "tokens_per_step": tokens_per_step,
        "steps_per_epoch": steps_per_epoch,
        "tokens_per_epoch": (
            tokens_per_step * steps_per_epoch if steps_per_epoch else None
        ),
        "global_step": (
            getattr(state, "global_step", None) if state is not None else None
        ),
        "num_train_epochs": float(getattr(args, "num_train_epochs", 0) or 0),
    }

    path = os.path.join(output_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=float)
    return path


def _max_vio(counts):
    """
    Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts Paper Eq. (4), per layer:

        MaxVio = (max_i Load_i - mean_i Load_i) / mean_i Load_i

    ``Load_i`` is the number of tokens routed to expert ``i``. No absolute
    value is used: the paper only measures how far the busiest expert is
    *above* the mean.

    Sanity bound: for a fixed top-k router, if every token picks the same k
    experts then max/mean = n/k, hence MaxVIO <= (n - k) / k. With 64 experts
    and top-6 the ceiling is 9.667, so values close to 9.7 mean a fully
    collapsed router, not a broken measurement.
    """
    counts = np.asarray(counts, dtype=np.float64).ravel()
    if counts.size == 0:
        return 0.0
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0

    mean_load = total / counts.size
    return float((float(counts.max()) - mean_load) / mean_load)


def _max_vio_ceiling(n_experts, k):
    """
    Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts Largest value Eq. (4) can return for a top-k router on ``n_experts``.

    total collapse onto a single k-set  ->  max/mean = n/k
                                        ->  MaxVio = (n - k) / k

    64 experts with top-6 gives 9.667. Returns ``None`` when k is unknown or
    outside (0, n).
    """
    try:
        n = int(n_experts)
        k = float(k)
    except (TypeError, ValueError):
        return None
    if n <= 1 or not np.isfinite(k) or k <= 0.0 or k >= n:
        return None
    return (n - k) / k


def _max_vio_normalized(counts, k):
    """
    MaxVIO scaled by its ceiling. 0 = perfect balance, 1 = every token routes
    to the same k experts. Values above 1 can only appear when the router
    dispatches fewer experts per token than the reference k; the caller clips
    them and warns once.
    """
    counts = np.asarray(counts, dtype=np.float64).ravel()
    if counts.size == 0 or float(counts.sum()) <= 0.0:
        return None

    ceiling = _max_vio_ceiling(counts.size, k)
    if ceiling is None or ceiling <= 0.0:
        return None
    return float(_max_vio(counts) / ceiling)


def _mean_max_vio(per_layer_counts):
    """
    MaxVIO averaged over the MoE layers, as reported in the paper.

    Layers that saw no token at all cannot define a ratio and are skipped
    instead of contributing a bogus 0.0.
    """
    values = [
        _max_vio(counts)
        for counts in per_layer_counts
        if np.asarray(counts, dtype=np.float64).sum() > 0.0
    ]
    return float(np.mean(values)) if values else 0.0


def _mean_max_vio_normalized(per_layer_counts, k):
    """
    Normalized MaxVIO averaged over the MoE layers, clipped to [0, 1].

    Returns ``(value, overflow)`` where ``overflow`` is True when at least one
    layer exceeded 1.0 before clipping (sparser realized dispatch than k).
    """
    values = []
    overflow = False
    for counts in per_layer_counts:
        value = _max_vio_normalized(counts, k)
        if value is None:
            continue
        if value > 1.0:
            overflow = True
        values.append(min(max(value, 0.0), 1.0))
    if not values:
        return None, overflow
    return float(np.mean(values)), overflow


class _GpuSampler:
    """
    Per-device GPU utilisation and used memory for any number of GPUs.
    """

    _SMI_FIELDS = "index,uuid,utilization.gpu,memory.used"

    def __init__(self):
        self._nvml = None
        self._mode = "none"
        self._devices = []          # [(label, nvml_handle or smi index)]
        self._labels = []
        self._checked = False
        self._warned = False
        self._lock = threading.RLock()

    # discovery
    @staticmethod
    def _cuda_device_count():
        try:
            if torch.cuda.is_available():
                return int(torch.cuda.device_count())
        except Exception:
            pass
        return 0

    @staticmethod
    def _uuid_candidates(uuid):
        text = str(uuid or "").strip()
        if text.lower().startswith("uuid:"):
            text = text.split(":", 1)[1].strip()
        if not text:
            return []
        candidates = [text]
        if text.startswith("GPU-"):
            candidates.append(text[4:])
        else:
            candidates.append("GPU-" + text)
        return list(dict.fromkeys(candidates))

    def _bind_nvml(self):
        import pynvml as nvml

        nvml.nvmlInit()
        count = int(nvml.nvmlDeviceGetCount())
        if count <= 0:
            raise RuntimeError("NVML reports no devices")

        devices = []
        for index in range(self._cuda_device_count()):
            try:
                uuid = torch.cuda.get_device_properties(index).uuid
            except Exception:
                uuid = None

            handle = None
            for candidate in self._uuid_candidates(uuid):
                try:
                    handle = nvml.nvmlDeviceGetHandleByUUID(candidate)
                    break
                except Exception:
                    handle = None
            if handle is not None:
                devices.append((f"cuda:{index}", handle))

        mode = "nvml-cuda"
        if not devices:
            devices = [
                (f"gpu:{index}", nvml.nvmlDeviceGetHandleByIndex(index))
                for index in range(count)
            ]
            mode = "nvml-all"

        self._nvml = nvml
        self._devices = devices
        self._labels = [label for label, _ in devices]
        self._mode = mode

    def _bind_smi(self):
        result = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={self._SMI_FIELDS}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0 or not result.stdout.strip():
            raise RuntimeError("nvidia-smi unavailable")

        devices = []
        for line in result.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 4:
                continue
            devices.append((f"gpu:{parts[0]}", parts[0]))
        if not devices:
            raise RuntimeError("no GPU rows from nvidia-smi")

        self._nvml = None
        self._devices = devices
        self._labels = [label for label, _ in devices]
        self._mode = "smi"

    def ensure_ready(self):
        with self._lock:
            if self._checked:
                return
            self._checked = True

            for binder in (self._bind_nvml, self._bind_smi):
                try:
                    binder()
                except Exception:
                    self._nvml = None
                    self._devices = []
                    self._labels = []
                    self._mode = "none"
                    continue
                if self.sample() is not None:
                    return
                self._nvml = None
                self._devices = []
                self._labels = []
                self._mode = "none"

            if not self._warned:
                print(
                    "[ResourceMonitorCallback] No GPU telemetry available "
                    "(NVML and nvidia-smi both failed); GPU metrics will read 0.0."
                )
                self._warned = True

    def refresh(self):
        """Re-discover the device set. Cheap; called once per epoch."""
        with self._lock:
            previous = list(self._labels)
            self._checked = False
            self.ensure_ready()
            if previous and self._labels and previous != self._labels:
                print(
                    "[ResourceMonitorCallback] GPU set changed: "
                    f"{previous} -> {self._labels}"
                )

    @property
    def labels(self):
        return list(self._labels)

    # sampling
    def sample(self):
        """Return ``{label: (util_pct, mem_gb)}``, or ``None`` if unreadable."""
        if not self._checked:
            self.ensure_ready()
        if self._mode in ("nvml-cuda", "nvml-all"):
            return self._sample_nvml()
        if self._mode == "smi":
            return self._sample_smi()
        return None

    def _sample_nvml(self):
        nvml = self._nvml
        if nvml is None:
            return None

        readings = {}
        for label, handle in self._devices:
            try:
                util = float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                mem = float(
                    nvml.nvmlDeviceGetMemoryInfo(handle).used
                ) / (1024.0 ** 3)
            except Exception:
                continue
            readings[label] = (util, mem)
        return readings or None

    def _sample_smi(self):
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    f"--query-gpu={self._SMI_FIELDS}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        except Exception:
            return None

        readings = {}
        for line in result.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 4:
                continue
            index, util, mem = parts[0], parts[2], parts[3]
            try:
                readings[f"gpu:{index}"] = (float(util), float(mem) / 1024.0)
            except ValueError:
                # e.g. "[N/A]" on MIG or an unsupported driver query
                continue
        return readings or None


class ResourceMonitorCallback(TrainerCallback):
    """
    Time-weighted mean and peak GPU usage, CPU usage, GPU memory and system
    memory per epoch, for one GPU or many.
    """

    def __init__(self, max_seq_len=None, sample_interval=0.5):
        self.max_seq_len = _valid_seq_len(max_seq_len)
        self.sample_interval = max(0.05, float(sample_interval))
        self.epoch_start_time = None
        self.epoch_tokens = 0
        self.resource_metrics = []
        self.step_count = 0

        self._gpu = _GpuSampler()
        self._stop = threading.Event()
        self._thread = None

        self._cpu_samples = []
        self._sys_mem_samples = []
        self._gpu_util = {}
        self._gpu_mem = {}

    def _reset_samples(self):
        self._cpu_samples = []
        self._sys_mem_samples = []
        self._gpu_util = {}
        self._gpu_mem = {}

    @staticmethod
    def _mean(values):
        return float(np.mean(values)) if values else 0.0

    @staticmethod
    def _peak(values):
        return float(np.max(values)) if values else 0.0

    def on_train_begin(self, args, state, control, **kwargs):
        self.max_seq_len = _resolve_max_seq_len(
            args=args,
            model=kwargs.get("model"),
            tokenizer=kwargs.get("tokenizer"),
            default=self.max_seq_len,
        )
        self._gpu.refresh()

    def on_epoch_begin(self, args, state, control, **kwargs):
        self._stop_sampling()

        self.epoch_start_time = time.time()
        self.epoch_tokens = 0
        self.step_count = 0
        self._reset_samples()

        # Re-discover the GPU set: handles single-GPU, multi-GPU and a changed
        # CUDA_VISIBLE_DEVICES between runs without any configuration.
        self._gpu.refresh()

        # Prime the CPU counter: the first call in a thread always returns 0.0
        # and would otherwise become a fake 0 % sample at the start of the epoch.
        try:
            psutil.cpu_percent(interval=None)
        except Exception:
            pass

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._sample_loop,
            name="resource-monitor",
            daemon=True,
        )
        self._thread.start()

    def _record_sample(self, cpu_interval=None):
        self._cpu_samples.append(float(psutil.cpu_percent(interval=cpu_interval)))
        self._sys_mem_samples.append(
            float(psutil.virtual_memory().used) / (1024.0 ** 3)
        )

        readings = self._gpu.sample()
        if not readings:
            return
        for label, (util, mem) in readings.items():
            self._gpu_util.setdefault(label, []).append(float(util))
            self._gpu_mem.setdefault(label, []).append(float(mem))

    def _sample_loop(self):
        while not self._stop.wait(self.sample_interval):
            try:
                self._record_sample()
            except Exception:
                # Telemetry must never kill training.
                continue

    def _stop_sampling(self):
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(1.0, 2.0 * self.sample_interval))

    def on_step_end(self, args, state, control, **kwargs):
        self.epoch_tokens += _tokens_per_step(self.max_seq_len)
        self.step_count += 1

    def on_epoch_end(self, args, state, control, **kwargs):
        self._stop_sampling()

        if not self._cpu_samples:
            # Epoch was shorter than one sampling interval; take a blocking
            # reading instead of reporting 0.0.
            try:
                self._record_sample(cpu_interval=0.1)
            except Exception:
                pass

        epoch_time = (
            time.time() - self.epoch_start_time
            if self.epoch_start_time is not None
            else 0.0
        )
        tokens_per_sec = self.epoch_tokens / epoch_time if epoch_time > 0 else 0.0

        per_gpu = {}
        util_means, util_peaks = [], []
        mem_means, mem_peaks = [], []
        for label in sorted(set(self._gpu_util) | set(self._gpu_mem)):
            utils = self._gpu_util.get(label, [])
            mems = self._gpu_mem.get(label, [])
            per_gpu[label] = {
                "util_mean": self._mean(utils),
                "util_peak": self._peak(utils),
                "mem_mean_gb": self._mean(mems),
                "mem_peak_gb": self._peak(mems),
            }
            if utils:
                util_means.append(per_gpu[label]["util_mean"])
                util_peaks.append(per_gpu[label]["util_peak"])
            if mems:
                mem_means.append(per_gpu[label]["mem_mean_gb"])
                mem_peaks.append(per_gpu[label]["mem_peak_gb"])

        gpu_util = float(np.mean(util_means)) if util_means else 0.0
        gpu_util_peak = float(np.max(util_peaks)) if util_peaks else 0.0
        gpu_mem_gb = float(np.mean(mem_means)) if mem_means else 0.0
        gpu_mem_gb_peak = float(np.max(mem_peaks)) if mem_peaks else 0.0

        cpu_pct = self._mean(self._cpu_samples)
        cpu_pct_peak = self._peak(self._cpu_samples)
        sys_mem_gb = self._mean(self._sys_mem_samples)
        sys_mem_gb_peak = self._peak(self._sys_mem_samples)

        stats = {
            "epoch": state.epoch,
            "gpu_mem_gb": gpu_mem_gb,
            "gpu_mem_gb_peak": gpu_mem_gb_peak,
            "sys_mem_gb": sys_mem_gb,
            "sys_mem_gb_peak": sys_mem_gb_peak,
            "gpu_util": gpu_util,
            "gpu_util_peak": gpu_util_peak,
            "cpu_pct": cpu_pct,
            "cpu_pct_peak": cpu_pct_peak,
            "tokens_per_sec": tokens_per_sec,
            "num_gpus": len(per_gpu),
            "gpus": per_gpu,
        }
        self.resource_metrics.append(stats)

        if not _is_main_process(args, state):
            return

        print(f"\nEpoch {state.epoch:.2f} Resources:")
        print(
            f" GPU Mem : {gpu_mem_gb:.1f} GB  (peak {gpu_mem_gb_peak:.1f} GB)"
        )
        print(
            f" Sys Mem : {sys_mem_gb:.1f} GB  (peak {sys_mem_gb_peak:.1f} GB)"
        )
        print(
            f" GPU Usage : {gpu_util:.1f} %  (peak {gpu_util_peak:.1f} %)"
        )
        print(
            f" CPU Usage : {cpu_pct:.1f} %  (peak {cpu_pct_peak:.1f} %)"
        )
        print(f" Tokens/s : {tokens_per_sec:.0f}")

        if len(per_gpu) > 1:
            for label, entry in sorted(per_gpu.items()):
                print(
                    f"   {label:<10s}"
                    f" util {entry['util_mean']:5.1f}% (peak {entry['util_peak']:5.1f}%)"
                    f"  mem {entry['mem_mean_gb']:5.1f} GB"
                    f" (peak {entry['mem_peak_gb']:5.1f} GB)"
                )

    def on_train_end(self, args, state, control, **kwargs):
        self._stop_sampling()
        self.save(args, state)

    def save(self, args, state=None):
        return _write_monitoring_file(
            _RESOURCE_METRICS_FILE,
            self.resource_metrics,
            args,
            state,
            max_seq_len=self.max_seq_len,
        )


class MoEMetricsCallback(TrainerCallback):
    """
    Measures MaxVIO over the routed experts, for both DeepSeekMoE (fixed
    top-k) and DYNMoE (dynamic routing).

    * ``MaxVIO_global`` : one count vector per MoE layer accumulated over the
      whole validation set, then Eq. (4) per layer, then averaged over layers.
    * ``MaxVIO_batch``  : same computation per optimizer step (i.e. per
      effective training batch, accumulation micro-batches included), then
      averaged over the steps of the epoch.

    Both use ``attention_mask`` so padding tokens never enter ``Load_i``.

    Alongside the paper metric, a bounded version is reported:

        MaxVIO_norm = MaxVIO / ((n_experts - k) / k)

    with ``k`` taken from ``config.num_experts_per_tok`` (so both models share
    one scale), then clipped to [0, 1]: 0 is perfect balance and 1 is complete
    collapse onto a single k-set. ``max_vio_k`` and ``max_vio_ceiling`` are
    stored next to the value so the ratio can be recomputed.

    In distributed runs the per-layer count vectors and the validation token
    count are summed across ranks, so MaxVIO describes the whole batch rather
    than one shard.

    The callback is **read-only** with respect to the model: it never updates
    router biases. Set ``drive_bias_updates=True`` only for a gate that has no
    other driver, otherwise the DYNMoE algorithm runs with doubled bias steps.
    """

    # Tokens per LM-head chunk; keeps the logits tensor ~100 MB instead of (the original source of the 1.2 GB OOM).
    _LOSS_CHUNK = 256

    def __init__(
        self,
        eval_dataset,
        tokenizer,
        data_collator,
        early_stop_patience=3,
        early_stop_threshold=0.001,
        max_seq_len=None,
        drive_bias_updates=False,
    ):
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.data_collator = data_collator
        self.max_seq_len = _valid_seq_len(max_seq_len)
        self.drive_bias_updates = bool(drive_bias_updates)

        self.last_train_loss = 0.0
        self.metrics_history = []
        self.max_vio_values = []
        self.batch_max_vio_values = []
        self.max_vio_norm_values = []
        self.batch_max_vio_norm_values = []
        self.gflops_values = []

        self.hooks = []
        self.gates = []
        self.n_experts_per_layer = []
        self.is_dynmoe = None

        # k used to normalize MaxVIO (activated experts per token)
        self._k_reference = None
        self._warned_no_k = False
        self._warned_norm_overflow = False

        # training: one accumulator per optimizer step
        self.step_layer_counts = {}
        # validation: one accumulator per MoE layer for the whole eval pass
        self.global_layer_counts = []
        self._collect_global = False
        self._eval_tokens = 0

        self.epoch_batch_max_vios = []
        self.epoch_batch_max_vios_norm = []

        self.best_eval_loss = float("inf")
        self.patience_counter = 0
        self.early_stop_patience = early_stop_patience
        self.early_stop_threshold = early_stop_threshold

        self._epoch_metrics_printed = False
        self._current_attention_mask = None
        self._model_input_hook = None
        self._trainer_eval_loss = None
        self._callback_eval_loss = None
        self._warned_no_mask = False
        self._warned_mask_mismatch = False
        self._warned_no_experts = False
        self._warned_saturated = False
        self._warned_bias_driver = False

    # trainer hooks
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            self.last_train_loss = logs["loss"]

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Reuse the loss the Trainer already computed when it evaluates."""
        if metrics is not None and metrics.get("eval_loss") is not None:
            self._trainer_eval_loss = float(metrics["eval_loss"])

    def on_train_begin(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        self.max_seq_len = _resolve_max_seq_len(
            args=args,
            model=model,
            tokenizer=self.tokenizer,
            default=self.max_seq_len,
        )
        self._attach_hooks_with_model(model)

    def on_train_end(self, args, state, control, **kwargs):
        self.save(args, state)
        self._remove_hooks()

    def save(self, args, state=None):
        return _write_monitoring_file(
            _MOE_METRICS_FILE,
            self.metrics_history,
            args,
            state,
            max_seq_len=self.max_seq_len,
            tokenizer=self.tokenizer,
        )

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch_batch_max_vios = []
        self.epoch_batch_max_vios_norm = []
        self.step_layer_counts = {}
        self._epoch_metrics_printed = False
        self._trainer_eval_loss = None
        self._callback_eval_loss = None

    def on_step_end(self, args, state, control, model=None, **kwargs):
        """One call per *optimizer* step, so counts cover the effective batch."""
        counts_by_layer = self.step_layer_counts
        self.step_layer_counts = {}

        # Summing across ranks keeps MaxVIO_batch a property of the whole
        # effective batch, not of one shard.
        counts_by_layer = self._reduce_counts(counts_by_layer)
        if not counts_by_layer:
            return

        device = None
        if model is not None:
            device = next(model.parameters()).device

        step_vios = []
        for layer_idx in sorted(counts_by_layer):
            counts = counts_by_layer[layer_idx]
            step_vios.append(_max_vio(counts))

            if (
                self.drive_bias_updates
                and self.is_dynmoe
                and device is not None
                and layer_idx < len(self.gates)
                and hasattr(self.gates[layer_idx], "update_biases")
            ):
                self.gates[layer_idx].update_biases(
                    torch.as_tensor(np.ascontiguousarray(counts), device=device)
                )

        if step_vios:
            # Eq. (4) per layer, then mean over layers -> one value per batch.
            self.epoch_batch_max_vios.append(float(np.mean(step_vios)))

            normalized = self._normalized_vio(
                [counts_by_layer[i] for i in sorted(counts_by_layer)]
            )
            if normalized is not None:
                self.epoch_batch_max_vios_norm.append(normalized)

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if model is None or self._epoch_metrics_printed:
            return

        unwrapped = model.module if hasattr(model, "module") else model
        moe_layers = self._get_moe_layers(unwrapped)
        if not moe_layers:
            if _is_main_process(args, state):
                print("[MoEMetricsCallback] No MoE layers found; skipping metrics.")
            return

        config = unwrapped.config
        num_moe_layers = len(moe_layers)

        self.global_layer_counts = [
            np.zeros(self._n_experts_of(layer), dtype=np.float64)
            for layer in moe_layers
        ]
        self._eval_tokens = 0
        self.step_layer_counts = {}

        was_training = unwrapped.training
        unwrapped.eval()
        self._collect_global = True
        try:
            gflops = self._run_eval_pass(unwrapped, args)
        finally:
            self._collect_global = False
            self._current_attention_mask = None
            if was_training:
                unwrapped.train()

        # Union of the validation shards seen by all ranks.
        self._reduce_global_counts()

        eval_loss = self._trainer_eval_loss
        if eval_loss is None:
            eval_loss = self._callback_eval_loss
        if eval_loss is None:
            for entry in reversed(getattr(state, "log_history", []) or []):
                if "eval_loss" in entry:
                    eval_loss = float(entry["eval_loss"])
                    break

        has_loss = eval_loss is not None and np.isfinite(eval_loss)
        if eval_loss is None:
            eval_loss = float("nan")

        if sum(float(c.sum()) for c in self.global_layer_counts) <= 0.0:
            if _is_main_process(args, state):
                print(
                    "[MoEMetricsCallback] WARNING: no expert assignments were "
                    "counted on the validation pass. MaxVIO_global below is NOT a "
                    "measurement of balance; check the gate output signature."
                )

        max_vio_global = _mean_max_vio(self.global_layer_counts)
        max_vio_batch = (
            float(np.mean(self.epoch_batch_max_vios))
            if self.epoch_batch_max_vios
            else 0.0
        )

        if not self.epoch_batch_max_vios and _is_main_process(args, state):
            print(
                "[MoEMetricsCallback] WARNING: no training-batch routing counts "
                "were collected this epoch; MaxVIO_batch is reported as 0."
            )

        # Average experts dispatched per token, measured on the validation set.
        total_activations = sum(
            float(counts.sum()) for counts in self.global_layer_counts
        )
        denominator = self._eval_tokens * max(num_moe_layers, 1)
        measured_k = total_activations / denominator if denominator > 0 else 0.0

        if self._k_reference is None and measured_k > 0:
            self._k_reference = float(measured_k)
            if not self._warned_no_k and _is_main_process(args, state):
                print(
                    "[MoEMetricsCallback] k not found in the config; using the "
                    f"measured average dispatch ({measured_k:.2f} experts/token) "
                    "to normalize MaxVIO."
                )
                self._warned_no_k = True

        max_vio_global_norm = self._normalized_vio(self.global_layer_counts)
        max_vio_batch_norm = (
            float(np.mean(self.epoch_batch_max_vios_norm))
            if self.epoch_batch_max_vios_norm
            else None
        )

        n_experts_reference = max(self.n_experts_per_layer or [0])
        max_vio_ceiling = (
            _max_vio_ceiling(n_experts_reference, self._k_reference)
            if self._k_reference
            else None
        )

        if self.is_dynmoe:
            avg_activated = measured_k
            expert_params = (
                2 * config.moe_intermediate_size * config.hidden_size
                + config.moe_intermediate_size
                + config.hidden_size
            )
            active_params = num_moe_layers * avg_activated * expert_params
            avg_routed_str = f"(avg routed: {avg_activated:.2f})"

            n_experts = max(self.n_experts_per_layer or [0])
            if (
                not self._warned_saturated
                and n_experts > 0
                and avg_activated >= n_experts - 1e-6
            ):
                if _is_main_process(args, state):
                    print(
                        "[MoEMetricsCallback] WARNING: the dynamic gate looks "
                        f"saturated (avg routed {avg_activated:.2f} of {n_experts} "
                        "experts per token). The gate is probably returning raw "
                        "scores instead of the dispatched expert set, which forces "
                        "MaxVIO towards 0."
                    )
                self._warned_saturated = True
        else:
            total_activated = getattr(config, "num_experts_per_tok", 2)

            expert_params = (
                3 * config.moe_intermediate_size * config.hidden_size
            )
            active_params = num_moe_layers * total_activated * expert_params
            avg_routed_str = ""

        metrics = {
            "epoch": state.epoch,
            "train_loss": self.last_train_loss,
            "eval_loss": eval_loss,
            "gflops": gflops,
            "max_vio_global": max_vio_global,
            "max_vio_batch": max_vio_batch,
            "max_vio_global_norm": max_vio_global_norm,
            "max_vio_batch_norm": max_vio_batch_norm,
            "max_vio_k": self._k_reference,
            "max_vio_ceiling": max_vio_ceiling,
            "avg_activated": measured_k,
            "active_params": active_params,
        }

        self.metrics_history.append(metrics)
        self.max_vio_values.append(max_vio_global)
        self.batch_max_vio_values.append(max_vio_batch)
        self.max_vio_norm_values.append(max_vio_global_norm)
        self.batch_max_vio_norm_values.append(max_vio_batch_norm)
        self.gflops_values.append(gflops)
        self._epoch_metrics_printed = True

        if _is_main_process(args, state):
            def _fmt(value):
                return f"{value:8.6f}" if value is not None else "     n/a"

            k_text = f"{self._k_reference:.2f}" if self._k_reference else "n/a"
            ceiling_text = (
                f"{max_vio_ceiling:.3f}" if max_vio_ceiling else "n/a"
            )
            print(f"\nEpoch {state.epoch:.2f} Metrics:")
            print(f" Loss          : {self.last_train_loss:8.4f}")
            print(f" Val_Loss      : {eval_loss:8.4f}")
            print(f" GFLOPs        : {gflops:8.2f}")
            print(f" MaxVIO_global : {_fmt(max_vio_global)}")
            print(f" MaxVIO_batch  : {_fmt(max_vio_batch)}")
            print(
                f" MaxVIO_norm   : global {_fmt(max_vio_global_norm)}"
                f" / batch {_fmt(max_vio_batch_norm)}"
                f"   (k={k_text}, ceiling {ceiling_text})"
            )
            print(f" Active Params : {active_params:,.0f} {avg_routed_str}")

        if has_loss:
            if eval_loss < self.best_eval_loss - self.early_stop_threshold:
                self.best_eval_loss = eval_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            if self.patience_counter >= self.early_stop_patience:
                if _is_main_process(args, state):
                    print("Early stopping triggered.")
                control.should_training_stop = True

    # normalized MaxVIO / distributed reduction 
    def _normalized_vio(self, per_layer_counts):
        """Bounded MaxVIO in [0, 1], or ``None`` when k is unknown."""
        if not self._k_reference:
            return None

        value, overflow = _mean_max_vio_normalized(
            per_layer_counts, self._k_reference
        )
        if overflow and not self._warned_norm_overflow and self._k_reference:
            print(
                "[MoEMetricsCallback] Normalized MaxVIO exceeded 1.0 and was "
                "clipped: the router dispatched fewer experts per token than "
                f"k={self._k_reference:.2f}, so the realized ceiling is higher "
                "than (n_experts - k) / k."
            )
            self._warned_norm_overflow = True
        return value

    def _reduce_counts(self, counts_by_layer):
        """
        Sum per-layer count vectors across ranks.

        The tensor shape is built from ``n_experts_per_layer`` so every rank
        enters the collective with the same shape, even when one rank happens
        to have no counts.
        """
        world = _distributed_world_size()
        layer_count = len(self.n_experts_per_layer)
        if world <= 1 or layer_count == 0:
            return counts_by_layer

        n_max = max(int(n) for n in self.n_experts_per_layer)
        if n_max <= 0:
            return counts_by_layer

        tensor = torch.zeros((layer_count, n_max), dtype=torch.float64)
        for layer_idx, counts in counts_by_layer.items():
            if layer_idx >= layer_count:
                continue
            counts = np.asarray(counts, dtype=np.float64).ravel()
            width = min(counts.size, n_max)
            if width > 0:
                tensor[layer_idx, :width] = torch.from_numpy(
                    counts[:width].astype(np.float64, copy=True)
                )

        tensor = _all_reduce_sum(tensor)

        reduced = {}
        for layer_idx, counts in counts_by_layer.items():
            if layer_idx >= layer_count:
                continue
            width = min(int(np.asarray(counts).size), n_max)
            if width <= 0:
                continue
            reduced[layer_idx] = tensor[layer_idx, :width].cpu().numpy().copy()
        return reduced

    def _reduce_global_counts(self):
        """Sum the validation-pass counts (and token count) across ranks."""
        world = _distributed_world_size()
        layer_count = len(self.global_layer_counts)
        if world <= 1 or layer_count == 0:
            return

        n_max = max(
            (int(np.asarray(c).size) for c in self.global_layer_counts),
            default=0,
        )
        if n_max <= 0:
            return

        tensor = torch.zeros((layer_count, n_max), dtype=torch.float64)
        for layer_idx, counts in enumerate(self.global_layer_counts):
            counts = np.asarray(counts, dtype=np.float64).ravel()
            width = min(counts.size, n_max)
            if width > 0:
                tensor[layer_idx, :width] = torch.from_numpy(
                    counts[:width].copy()
                )

        tensor = _all_reduce_sum(tensor)
        for layer_idx, counts in enumerate(self.global_layer_counts):
            width = min(int(np.asarray(counts).size), n_max)
            if width <= 0:
                continue
            self.global_layer_counts[layer_idx] = (
                tensor[layer_idx, :width].cpu().numpy().copy()
            )

        tokens = torch.tensor([float(self._eval_tokens)], dtype=torch.float64)
        self._eval_tokens = int(round(float(_all_reduce_sum(tokens).item())))

    # validation pass 
    def _run_eval_pass(self, model, args):
        """
        Single pass over the validation set.

        The backbone provides both the routing counts and the hidden states;
        the LM head is applied in token chunks so the ``[tokens, vocab]``
        logits are never materialised at full size.
        """
        device = next(model.parameters()).device
        batch_size = int(getattr(args, "per_device_eval_batch_size", 8) or 8)
        batch_size = max(1, batch_size)

        dataloader = DataLoader(
            self.eval_dataset,
            batch_size=batch_size,
            collate_fn=self.data_collator,
            shuffle=False,
        )

        backbone = getattr(model, "model", None)
        if backbone is None:
            backbone = model

        need_loss = self._trainer_eval_loss is None

        per_batch_flops = None
        num_batches = 0
        total_loss = 0.0
        total_loss_tokens = 0

        with torch.no_grad():
            for index, batch in enumerate(dataloader):
                batch = {
                    key: value.to(device)
                    for key, value in batch.items()
                    if isinstance(value, torch.Tensor)
                }
                labels = batch.get("labels")
                inputs = {
                    key: value
                    for key, value in batch.items()
                    if key != "labels"
                }
                self._current_attention_mask = inputs.get("attention_mask")

                if index == 0:
                    per_batch_flops, outputs = self._measure_flops(
                        model, backbone, inputs
                    )
                    if outputs is None:
                        outputs = backbone(**inputs)
                else:
                    outputs = backbone(**inputs)

                num_batches += 1

                if self._collect_global:
                    mask = self._current_attention_mask
                    if mask is not None:
                        self._eval_tokens += int(
                            mask.to(dtype=torch.bool).sum().item()
                        )
                    elif "input_ids" in inputs:
                        # No mask -> every position is a real token.
                        self._eval_tokens += int(inputs["input_ids"].numel())

                if need_loss and labels is not None:
                    hidden = getattr(outputs, "last_hidden_state", None)
                    if hidden is None and isinstance(outputs, torch.Tensor):
                        hidden = outputs
                    if hidden is not None:
                        loss_sum, n_tokens = self._chunked_lm_loss(
                            model, hidden, labels
                        )
                        total_loss += loss_sum
                        total_loss_tokens += n_tokens

        if total_loss_tokens > 0:
            self._callback_eval_loss = total_loss / total_loss_tokens

        if not per_batch_flops or num_batches == 0:
            return 0.0
        return per_batch_flops * num_batches / 1e9

    def _chunked_lm_loss(self, model, hidden, labels):
        """Cross-entropy over shifted tokens, LM head applied in chunks."""
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None:
            return 0.0, 0

        loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=-100)
        total_loss = 0.0
        total_tokens = 0

        batch_size, seq_len = labels.shape[0], labels.shape[1]
        chunk = max(1, int(self._LOSS_CHUNK))

        for row in range(batch_size):
            row_hidden = hidden[row]
            row_labels = labels[row].reshape(seq_len)

            for start in range(0, max(seq_len - 1, 0), chunk):
                end = min(start + chunk, seq_len - 1)
                if end <= start:
                    break

                logits = lm_head(row_hidden[start:end])
                targets = row_labels[start + 1:end + 1]
                total_loss += loss_fct(logits, targets).item()
                total_tokens += int((targets != -100).sum().item())

        return total_loss, total_tokens

    @staticmethod
    def _measure_flops(model, backbone, inputs):
        """
        FLOPs of one forward pass (LM head added analytically).

        Returns ``(flops, outputs)``. ``outputs`` is returned even when the
        counter fails *after* the forward, so the caller never re-runs the
        batch and never double-counts its routing statistics.
        """
        try:
            from torch.utils.flop_counter import FlopCounterMode
        except Exception:
            return None, None

        outputs = None
        flops = None
        try:
            with FlopCounterMode(display=False) as counter:
                outputs = backbone(**inputs)
            flops = float(counter.get_total_flops())
        except Exception:
            flops = None

        if flops is None:
            return None, outputs

        config = getattr(model, "config", None)
        hidden = getattr(config, "hidden_size", None)
        vocab = getattr(config, "vocab_size", None)
        input_ids = inputs.get("input_ids")
        if (
            getattr(model, "lm_head", None) is not None
            and hidden is not None
            and vocab is not None
            and input_ids is not None
        ):
            flops += 2.0 * float(hidden) * float(vocab) * float(input_ids.numel())

        return (flops or None), outputs

    # routing hooks 
    def _routing_hook(self, module, inputs, output, layer_idx):
        if self._collect_global:
            write_global = True
        elif module.training:
            write_global = False
        else:
            # Trainer's own evaluation pass: never counted twice.
            return

        counts = self._count_assignments(module, output, layer_idx)
        if counts is None:
            return

        if write_global:
            if layer_idx < len(self.global_layer_counts):
                self.global_layer_counts[layer_idx] += counts
        else:
            if layer_idx in self.step_layer_counts:
                self.step_layer_counts[layer_idx] += counts
            else:
                self.step_layer_counts[layer_idx] = counts

    def _count_assignments(self, module, output, layer_idx):
        """Return one count vector of length ``n_routed_experts``."""
        n_experts = self._layer_n_experts(module, layer_idx)
        if n_experts <= 0:
            if not self._warned_no_experts:
                print(
                    "[MoEMetricsCallback] Could not determine "
                    "n_routed_experts for a gate; its routing counts are "
                    "skipped. MaxVIO would silently read 0 for this layer."
                )
                self._warned_no_experts = True
            return None

        tensors = (output,) if isinstance(output, torch.Tensor) else tuple(output)
        index_tensor = None
        weight_tensor = None
        dense_tensor = None
        for item in tensors:
            if not isinstance(item, torch.Tensor) or item.dim() < 2:
                continue
            if item.is_floating_point():
                if weight_tensor is None:
                    weight_tensor = item
                if dense_tensor is None and item.shape[-1] == n_experts:
                    dense_tensor = item
            elif index_tensor is None:
                index_tensor = item

        dense = (
            self._count_from_dense(dense_tensor, n_experts)
            if dense_tensor is not None
            else None
        )
        topk = (
            self._count_from_topk(index_tensor, weight_tensor, n_experts)
            if index_tensor is not None
            else None
        )

        if self.is_dynmoe:
            # Dynamic routing dispatches a variable number of experts, so the
            # dense dispatched set is authoritative -- unless it is saturated
            # (every expert positive for every token), which means it holds raw
            # scores and would make MaxVIO collapse to 0.
            if dense is not None and not self._is_saturated(dense, n_experts):
                return dense[0]
            if topk is not None:
                return topk[0]
            return dense[0] if dense is not None else None

        if topk is not None:
            return topk[0]
        return dense[0] if dense is not None else None

    @staticmethod
    def _is_saturated(counts_and_tokens, n_experts):
        counts, n_tokens = counts_and_tokens
        if n_tokens <= 0 or n_experts <= 0:
            return False
        return float(counts.sum()) >= float(n_experts) * float(n_tokens) * 0.999

    def _count_from_dense(self, tensor, n_experts):
        """Count experts active per token in a dense (tokens, n_experts) tensor."""
        flat = tensor.reshape(-1, tensor.shape[-1])
        flat = self._apply_token_mask(flat)
        if flat is None or flat.shape[0] == 0:
            return None

        counts = (flat > 1e-8).to(torch.float64).sum(dim=0).cpu().numpy()
        return counts, int(flat.shape[0])

    def _count_from_topk(self, indices, weights, n_experts):
        """
        Count dispatched experts from a top-k index tensor.

        ``weights`` (when it has the same shape) identifies real slots, so
        padded rows of a variable-k router are not credited to expert 0.
        """
        idx = indices.reshape(-1, indices.shape[-1])
        w = None
        if (
            weights is not None
            and weights.dim() >= 2
            and weights.shape == indices.shape
        ):
            w = weights.reshape(-1, indices.shape[-1])

        idx, w = self._apply_token_mask_pair(idx, w)
        if idx is None or idx.shape[0] == 0:
            return None

        idx = idx.to(torch.long)
        valid = (idx >= 0) & (idx < n_experts)
        if w is not None:
            valid = valid & (w > 0)
        flat = idx[valid]
        if flat.numel() == 0:
            return None

        counts = torch.bincount(flat, minlength=n_experts)
        return counts.to(torch.float64).cpu().numpy(), int(idx.shape[0])

    def _apply_token_mask(self, flat):
        """Drop padding rows so ``Load_i`` counts real tokens only."""
        mask = self._current_attention_mask
        if mask is None:
            self._warn_mask(no_mask=True)
            return flat

        mask = mask.reshape(-1)
        if mask.numel() != flat.shape[0]:
            self._warn_mask(no_mask=False, got=mask.numel(), want=flat.shape[0])
            return flat

        return flat[mask.to(device=flat.device, dtype=torch.bool)]

    def _apply_token_mask_pair(self, flat, other):
        mask = self._current_attention_mask
        if mask is None:
            self._warn_mask(no_mask=True)
            return flat, other

        mask = mask.reshape(-1)
        if mask.numel() != flat.shape[0]:
            self._warn_mask(no_mask=False, got=mask.numel(), want=flat.shape[0])
            return flat, other

        keep = mask.to(device=flat.device, dtype=torch.bool)
        if other is not None:
            return flat[keep], other[keep]
        return flat[keep], None

    def _warn_mask(self, no_mask, got=0, want=0):
        if no_mask and not self._warned_no_mask:
            print(
                "[MoEMetricsCallback] attention_mask was not captured; "
                "padding tokens are included in the expert loads."
            )
            self._warned_no_mask = True
        elif not no_mask and not self._warned_mask_mismatch:
            print(
                "[MoEMetricsCallback] attention_mask size "
                f"({got}) != routed tokens ({want}); "
                "padding tokens are included in the expert loads."
            )
            self._warned_mask_mismatch = True

    def _capture_model_inputs(self, module, args, kwargs):
        attention_mask = kwargs.get("attention_mask")
        if attention_mask is None and len(args) > 1:
            attention_mask = args[1]
        self._current_attention_mask = attention_mask

    def _get_layer_list(self, model):
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return model.model.layers
        if (
            hasattr(model, "transformer")
            and hasattr(model.transformer, "decoder")
            and hasattr(model.transformer.decoder, "layers")
        ):
            return model.transformer.decoder.layers
        if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            return model.transformer.h
        for name, module in model.named_modules():
            if name.endswith(".layers") or name == "layers":
                if isinstance(module, torch.nn.ModuleList):
                    return module
        raise AttributeError("Could not locate the layer container in the model.")

    def _get_moe_layers(self, model):
        all_layers = self._get_layer_list(model)
        return [
            layer
            for layer in all_layers
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate")
        ]

    @staticmethod
    def _n_experts_of(layer):
        gate = layer.mlp.gate
        for owner in (gate, getattr(layer, "mlp", None)):
            if owner is None:
                continue
            value = getattr(owner, "n_routed_experts", None)
            if value:
                return int(value)
            experts = getattr(owner, "experts", None)
            if experts is not None and hasattr(experts, "__len__") and len(experts):
                return int(len(experts))
        return 0

    def _layer_n_experts(self, module, layer_idx):
        if layer_idx < len(self.n_experts_per_layer):
            value = self.n_experts_per_layer[layer_idx]
            if value > 0:
                return value
        return int(getattr(module, "n_routed_experts", 0) or 0)

    def _remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.gates = []
        self.n_experts_per_layer = []
        if self._model_input_hook is not None:
            self._model_input_hook.remove()
            self._model_input_hook = None
        self._current_attention_mask = None

    def _attach_hooks_with_model(self, model):
        self._remove_hooks()
        if model is None:
            return

        unwrapped = model.module if hasattr(model, "module") else model

        # k for the normalized metric: taken from the model config so both
        # runs share one ceiling, falling back to the measured dispatch later.
        k_value = getattr(getattr(unwrapped, "config", None),
                          "num_experts_per_tok", None)
        try:
            k_value = float(k_value)
        except (TypeError, ValueError):
            k_value = None
        if k_value is not None and k_value > 0:
            self._k_reference = k_value
        elif not self._warned_no_k:
            print(
                "[MoEMetricsCallback] config.num_experts_per_tok is missing or "
                "invalid; the normalized MaxVIO will fall back to the measured "
                "average dispatch of the first epoch."
            )
            self._warned_no_k = True

        moe_layers = self._get_moe_layers(unwrapped)
        if not moe_layers:
            print("[MoEMetricsCallback] No MoE layers found. No hooks attached.")
            return

        self._model_input_hook = unwrapped.register_forward_pre_hook(
            self._capture_model_inputs, with_kwargs=True
        )

        self.is_dynmoe = any(
            hasattr(layer.mlp.gate, "thresholds")
            or hasattr(layer.mlp.gate, "update_biases")
            or hasattr(layer.mlp.gate, "adaptive_tune")
            for layer in moe_layers
        )

        self.gates = []
        self.n_experts_per_layer = []
        for idx, layer in enumerate(moe_layers):
            gate = layer.mlp.gate
            self.gates.append(gate)
            self.n_experts_per_layer.append(self._n_experts_of(layer))
            hook = gate.register_forward_hook(
                lambda m, i, o, idx=idx: self._routing_hook(m, i, o, idx)
            )
            self.hooks.append(hook)

        if (
            self.is_dynmoe
            and not self.drive_bias_updates
            and not self._warned_bias_driver
        ):
            driven = any(hasattr(gate, "update_biases") for gate in self.gates)
            if driven:
                print(
                    "[MoEMetricsCallback] Monitoring is read-only: router bias "
                    "updates are left to the DYNMoE callback. Pass "
                    "drive_bias_updates=True only if nothing else updates them."
                )
            self._warned_bias_driver = True

        kind = "DYNMoE" if self.is_dynmoe else "standard DeepSeekMoE"
        print(f"[MoEMetricsCallback] Attached {len(self.hooks)} hooks for {kind}")


_PANEL_SPECS = (
    ("val_loss", "Val_Loss", "cross-entropy (nats/token)",
     ("eval_loss", "val_loss", "validation_loss")),
    ("gflops", "GFLOPs", "GFLOPs",
     ("gflops", "g_flops")),
    ("max_vio_global", "MaxVIO_global", "MaxVIO",
     ("max_vio_global", "maxvio_global")),
    ("max_vio_batch", "MaxVIO_batch", "MaxVIO",
     ("max_vio_batch", "maxvio_batch")),
    ("max_vio_global_norm", "MaxVIO_global (normalized)",
     "fraction of ceiling",
     ("max_vio_global_norm", "maxvio_global_norm")),
    ("max_vio_batch_norm", "MaxVIO_batch (normalized)",
     "fraction of ceiling",
     ("max_vio_batch_norm", "maxvio_batch_norm")),
    ("gpu_mem", "GPU Mem (epoch mean)", "GB",
     ("gpu_mem_gb", "gpu_mem", "gpu_memory_gb")),
    ("gpu_mem_peak", "GPU Mem (peak)", "GB",
     ("gpu_mem_gb_peak", "gpu_mem_peak", "gpu_mem_peak_gb")),
    ("sys_mem", "Sys Mem (epoch mean)", "GB",
     ("sys_mem_gb", "sys_mem", "system_mem_gb")),
    ("sys_mem_peak", "Sys Mem (peak)", "GB",
     ("sys_mem_gb_peak", "sys_mem_peak", "sys_mem_peak_gb")),
    ("gpu_util", "GPU Usage (epoch mean)", "%",
     ("gpu_util", "gpu_usage", "gpu_util_pct")),
    ("gpu_util_peak", "GPU Usage (peak)", "%",
     ("gpu_util_peak", "gpu_usage_peak", "gpu_util_pct_peak")),
    ("cpu_util", "CPU Usage (epoch mean)", "%",
     ("cpu_pct", "cpu_util", "cpu_usage")),
    ("cpu_util_peak", "CPU Usage (peak)", "%",
     ("cpu_pct_peak", "cpu_util_peak", "cpu_usage_peak")),
)


def _read_json_file(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _epoch_key(record):
    try:
        return round(float(record.get("epoch", 0.0)), 6)
    except (TypeError, ValueError):
        return 0.0


def _merge_records(resource_metrics, moe_metrics):
    """Outer-join the two per-epoch lists on ``epoch``."""
    merged = {}
    for record in list(resource_metrics or []):
        if isinstance(record, dict):
            merged.setdefault(_epoch_key(record), {}).update(record)
    for record in list(moe_metrics or []):
        if isinstance(record, dict):
            merged.setdefault(_epoch_key(record), {}).update(record)
    return [merged[key] for key in sorted(merged)]


def _build_run(resource_payload, moe_payload, name):
    resource_payload = resource_payload or {}
    moe_payload = moe_payload or {}

    records = _merge_records(
        resource_payload.get("metrics"),
        moe_payload.get("metrics"),
    )
    return {
        "name": name,
        "records": records,
        "tokens_per_step": _first_not_none(
            resource_payload.get("tokens_per_step"),
            moe_payload.get("tokens_per_step"),
        ),
        "steps_per_epoch": _first_not_none(
            resource_payload.get("steps_per_epoch"),
            moe_payload.get("steps_per_epoch"),
        ),
        "tokens_per_epoch": _first_not_none(
            resource_payload.get("tokens_per_epoch"),
            moe_payload.get("tokens_per_epoch"),
        ),
    }


def _load_from_callbacks(source):
    items = source if isinstance(source, (list, tuple)) else [source]
    resource_metrics, moe_metrics = [], []
    found = False
    for item in items:
        if hasattr(item, "resource_metrics"):
            resource_metrics = list(getattr(item, "resource_metrics") or [])
            found = True
        if hasattr(item, "metrics_history"):
            moe_metrics = list(getattr(item, "metrics_history") or [])
            found = True
    if not found:
        return None
    return _build_run(
        {"metrics": resource_metrics, "tokens_per_step": _tokens_per_step()},
        {"metrics": moe_metrics, "tokens_per_step": _tokens_per_step()},
        "callbacks",
    )


def load_monitoring_metrics(source):
    """Load one run's monitoring metrics.

    ``source`` may be:
      * a run directory containing ``resource_metrics.json`` / ``moe_metrics.json``
      * either of those JSON files directly
      * a ``ResourceMonitorCallback`` / ``MoEMetricsCallback`` (or both, as a list)
    """
    from pathlib import Path

    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.is_dir():
            resource_payload = _read_json_file(path / _RESOURCE_METRICS_FILE)
            moe_payload = _read_json_file(path / _MOE_METRICS_FILE)
            if resource_payload is None and moe_payload is None:
                raise FileNotFoundError(
                    f"No {_RESOURCE_METRICS_FILE} or {_MOE_METRICS_FILE} in {path}. "
                    "Re-run training with this version of monitoring.py so the "
                    "callbacks can write their metrics."
                )
            return _build_run(resource_payload, moe_payload, str(path))

        if path.is_file():
            payload = _read_json_file(path)
            if payload is None:
                raise FileNotFoundError(f"Could not read {path}")
            if "resource" in path.name:
                return _build_run(payload, None, str(path))
            return _build_run(None, payload, str(path))

        raise FileNotFoundError(f"Monitoring source not found: {path}")

    loaded = _load_from_callbacks(source)
    if loaded is not None:
        return loaded

    raise TypeError(
        "Unsupported monitoring source. Pass a run directory, a metrics JSON "
        f"file, or the callbacks. Got {type(source)!r}"
    )


def _record_value(record, fields):
    for field in fields:
        if field in record:
            try:
                value = float(record[field])
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                return value
    return None


def _series(records, fields, tokens_per_epoch):
    xs, ys = [], []
    for index, record in enumerate(records):
        value = _record_value(record, fields)
        if value is None:
            continue

        if record.get("tokens_seen") is not None:
            x = float(record["tokens_seen"])
        elif tokens_per_epoch:
            x = float(record.get("epoch", index)) * float(tokens_per_epoch)
        else:
            x = float(record.get("epoch", index))

        xs.append(x)
        ys.append(value)

    if not xs:
        return None, None
    order = np.argsort(xs)
    return np.asarray(xs, dtype=float)[order], np.asarray(ys, dtype=float)[order]


def _choose_token_unit(max_value):
    if max_value >= 1e9:
        return "B", 1e9
    if max_value >= 1e6:
        return "M", 1e6
    if max_value >= 1e3:
        return "K", 1e3
    return "", 1.0


def plot_training_comparison(
    baseline,
    dynmoe,
    output_path="training_comparison.png",
    tokens_per_step=None,
    steps_per_epoch=None,
    figsize=(15.0, 26.0),
    dpi=150,
    title="Training: DeepSeekMoE vs DeepSeekMoE + DYNMoE",
    baseline_label="Baseline training",
    dynmoe_label="DYNMoE training",
    colors=("#E69F00", "#0072B2"),
    annotate_final=True,
    show=False,
    verbose=True,
):
    """Plot the fourteen training metrics for baseline vs DYNMoE.
    """
    import matplotlib.pyplot as plt

    base = load_monitoring_metrics(baseline)
    dyn = load_monitoring_metrics(dynmoe)

    tokens_per_step = _first_not_none(
        tokens_per_step, base["tokens_per_step"], dyn["tokens_per_step"]
    )
    steps_per_epoch = _first_not_none(
        steps_per_epoch, base["steps_per_epoch"], dyn["steps_per_epoch"]
    )

    if tokens_per_step and steps_per_epoch:
        tokens_per_epoch = float(tokens_per_step) * float(steps_per_epoch)
    else:
        tokens_per_epoch = _first_not_none(
            base["tokens_per_epoch"], dyn["tokens_per_epoch"]
        )

    # Resolve the x unit once, from the largest x across both runs.
    max_x = 0.0
    for run in (base, dyn):
        for _, _, _, fields in _PANEL_SPECS:
            xs, _ = _series(run["records"], fields, tokens_per_epoch)
            if xs is not None and xs.size:
                max_x = max(max_x, float(xs.max()))

    if tokens_per_epoch:
        x_unit, x_scale = _choose_token_unit(max_x)
        xlabel = f"Training tokens ({x_unit})" if x_unit else "Training tokens"
    else:
        x_unit, x_scale = "", 1.0
        xlabel = "Epoch"

    n_panels = len(_PANEL_SPECS)
    ncols = 3
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes_grid = plt.subplots(
        nrows, ncols, figsize=figsize, squeeze=False, sharex=False
    )
    axes = list(axes_grid.ravel())

    summary = []
    series = {}

    for ax, (key, panel_title, ylabel, fields) in zip(axes, _PANEL_SPECS):
        panel_series = {}

        for model_index, (run, color, label) in enumerate((
            (base, colors[0], baseline_label),
            (dyn, colors[1], dynmoe_label),
        )):
            xs, ys = _series(run["records"], fields, tokens_per_epoch)
            if xs is None:
                continue

            xs = xs / x_scale
            panel_series[label] = (xs, ys)
            marker = "o" if xs.size <= 20 else None

            ax.plot(
                xs, ys,
                color=color, linewidth=2.0,
                marker=marker, markersize=5,
                label=label, zorder=3,
            )

            if annotate_final:
                ax.annotate(
                    f"{ys[-1]:.4g}",
                    xy=(xs[-1], ys[-1]),
                    # nudge the two labels apart when the curves coincide
                    xytext=(4, 6 if model_index == 0 else -6),
                    textcoords="offset points",
                    color=color, fontsize=8, va="center",
                    annotation_clip=False,
                )

            summary.append({
                "metric": key,
                "panel": panel_title,
                "model": label,
                "first": float(ys[0]),
                "final": float(ys[-1]),
                "min": float(np.min(ys)),
                "max": float(np.max(ys)),
                "n_points": int(ys.size),
            })

        series[key] = panel_series

        ax.set_title(panel_title, fontsize=12)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, linewidth=0.6)
        ax.margins(x=0.08)

        if not panel_series:
            ax.text(
                0.5, 0.5, "not recorded",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=10, color="0.45",
            )
            ax.set_yticks([])
        elif key in ("gpu_util", "cpu_util", "gpu_util_peak", "cpu_util_peak"):
            ax.set_ylim(0.0, 100.0)
        elif key in ("max_vio_global_norm", "max_vio_batch_norm"):
            ax.set_ylim(0.0, 1.05)
        elif key in ("gpu_mem", "sys_mem", "gpu_mem_peak", "sys_mem_peak"):
            values = np.concatenate([v for _, v in panel_series.values()])
            finite = values[np.isfinite(values)]
            if finite.size and np.nanmin(finite) < 0.25 * np.nanmax(finite):
                ax.set_ylim(bottom=0.0)

    for ax in axes[n_panels:]:
        ax.set_visible(False)

    for index, ax in enumerate(axes[:n_panels]):
        if index >= (nrows - 1) * ncols:
            ax.set_xlabel(xlabel)

    from matplotlib.lines import Line2D

    label_colors = {baseline_label: colors[0], dynmoe_label: colors[1]}
    plotted = list(dict.fromkeys(row["model"] for row in summary))
    handles = [
        Line2D([0], [0], color=label_colors.get(label, "0.4"),
               linewidth=2.0, marker="o")
        for label in plotted
    ]
    if handles:
        fig.legend(
            handles, plotted,
            loc="upper center", ncol=len(handles), frameon=False,
            fontsize=11, bbox_to_anchor=(0.5, 0.995),
        )

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965), h_pad=2.0, w_pad=1.5)

    if output_path:
        output_path = str(output_path)
        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        if verbose:
            print(f"Saved comparison figure: {output_path}")

    if show:
        plt.show()

    return {
        "fig": fig,
        "axes": axes,
        "series": series,
        "summary": summary,
        "tokens_per_epoch": tokens_per_epoch,
        "x_unit": x_unit,
        "output_path": output_path,
    }


def print_monitoring_summary(result):
    """Print first/final/min/max per metric, per model.

    Each model's rows are listed independently; no cross-model delta is
    computed here so the table stays a faithful record of what each run
    actually measured.
    """
    summary = result.get("summary") or []
    if not summary:
        print("No monitoring metrics to summarise.")
        return

    print("\nTraining monitoring comparison")
    print("=" * 108)
    print(
        f"{'metric':<28s}{'model':<30s}"
        f"{'first':>12s}{'final':>12s}{'min':>12s}{'max':>12s}"
    )
    print("-" * 108)

    for row in summary:
        print(
            f"{row['panel']:<28s}{row['model']:<30s}"
            f"{row['first']:>12.4g}{row['final']:>12.4g}"
            f"{row['min']:>12.4g}{row['max']:>12.4g}"
        )

    print("=" * 108)
    if result.get("tokens_per_epoch"):
        print(f"tokens/epoch: {result['tokens_per_epoch']:,.0f}")


# Convenience alias
plot_comparison = plot_training_comparison