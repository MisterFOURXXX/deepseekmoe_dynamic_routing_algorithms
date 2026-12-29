import sys
sys.path.append("..")

import os
import json
import time
import threading
import subprocess
import importlib.util
import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import TrainerCallback

from .config import (
    MAX_SEQ_LEN,
    PER_DEVICE_BATCH,
    GRAD_ACCUM,
    EARLY_STOPPING_PATIENCE,
    EARLY_STOPPING_THRESHOLD,
    world_size,
)


def _ensure_usable_mpl_backend():
    backend = os.environ.get("MPLBACKEND", "")
    if not backend.startswith("module://"):
        return

    module_name = backend[len("module://"):].strip()
    try:
        available = bool(module_name) and importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, AttributeError):
        available = False
    if not available:
        os.environ.pop("MPLBACKEND", None)


_ensure_usable_mpl_backend()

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


def _runtime_batch_shape(args=None, per_device_batch=None, grad_accum=None):
    per_device = _valid_seq_len(per_device_batch)
    accum = _valid_seq_len(grad_accum)

    if per_device is None and args is not None:
        per_device = _valid_seq_len(
            getattr(args, "per_device_train_batch_size", None)
        )
    if accum is None and args is not None:
        accum = _valid_seq_len(
            getattr(args, "gradient_accumulation_steps", None)
        )

    if per_device is None:
        per_device = int(PER_DEVICE_BATCH)
    if accum is None:
        accum = int(GRAD_ACCUM)

    world = _distributed_world_size()
    if world <= 1:
        world = int(getattr(args, "world_size", 0) or 0) if args is not None else 0
    if world <= 1:
        world = int(world_size) if world_size else 1

    return max(int(per_device), 1), max(int(world), 1), max(int(accum), 1)


def _tokens_per_step(
    max_seq_len=None,
    args=None,
    per_device_batch=None,
    grad_accum=None,
):
    seq_len = _valid_seq_len(max_seq_len)
    if seq_len is None:
        seq_len = _resolve_max_seq_len()

    per_device, world, accum = _runtime_batch_shape(
        args, per_device_batch=per_device_batch, grad_accum=grad_accum
    )
    return per_device * world * accum * int(seq_len)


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
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size())
    except Exception:
        pass
    return 1


def _all_reduce_sum(tensor):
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
    per_device_batch=None,
    grad_accum=None,
):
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
    tokens_per_step = _tokens_per_step(
        resolved_max_seq_len,
        args=args,
        per_device_batch=per_device_batch,
        grad_accum=grad_accum,
    )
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
    counts = np.asarray(counts, dtype=np.float64).ravel()
    if counts.size == 0:
        return 0.0
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0

    mean_load = total / counts.size
    return float((float(counts.max()) - mean_load) / mean_load)


def _max_vio_ceiling(n_experts, k):
    try:
        n = int(n_experts)
        k = float(k)
    except (TypeError, ValueError):
        return None
    if n <= 1 or not np.isfinite(k) or k <= 0.0 or k >= n:
        return None
    return (n - k) / k


def _positive_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value) or value <= 0.0:
        return None
    return value


def _finite_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value) or value < 0.0:
        return None
    return value


def _normalize_max_vio(value, ceiling):
    if ceiling is None or ceiling <= 0.0:
        return None, False
    if value is None or not np.isfinite(value):
        return None, False

    ratio = float(value) / float(ceiling)
    return float(min(max(ratio, 0.0), 1.0)), bool(ratio > 1.0)


def _mean_max_vio(per_layer_counts):
    values = [
        _max_vio(counts)
        for counts in per_layer_counts
        if np.asarray(counts, dtype=np.float64).sum() > 0.0
    ]
    return float(np.mean(values)) if values else 0.0


class _GpuSampler:
    _SMI_FIELDS = "index,uuid,utilization.gpu,memory.used"

    def __init__(self):
        self._nvml = None
        self._mode = "none"
        self._devices = []          
        self._labels = []
        self._checked = False
        self._warned = False
        self._lock = threading.RLock()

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

    def sample(self):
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
                continue
        return readings or None


class ResourceMonitorCallback(TrainerCallback):
    def __init__(self, max_seq_len=None, sample_interval=0.5,
                 per_device_batch=None, grad_accum=None):
        self.max_seq_len = _valid_seq_len(max_seq_len)
        self.sample_interval = max(0.05, float(sample_interval))
        self.per_device_batch = _valid_seq_len(per_device_batch)
        self.grad_accum = _valid_seq_len(grad_accum)
        self.epoch_start_time = None
        self.epoch_tokens = 0
        self.resource_metrics = []
        self.step_count = 0
        self._last_step = None

        self._process = psutil.Process(os.getpid())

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
        self._last_step = None
        self._reset_samples()

        self._gpu.refresh()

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
        
        # ── ACCURATE SYSTEM MEMORY TRACKING (PSS) ──
        # Use PSS (Proportional Set Size) to avoid double-counting shared memory 
        # (like Arrow dataset mmap or PyTorch shared tensors between workers).
        try:
            try:
                # Linux only: PSS correctly handles shared memory
                mem_bytes = self._process.memory_full_info().pss
                for child in self._process.children(recursive=True):
                    try:
                        mem_bytes += child.memory_full_info().pss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except AttributeError:
                # Fallback to USS if PSS is not available (e.g., non-Linux)
                mem_bytes = self._process.memory_full_info().uss
                for child in self._process.children(recursive=True):
                    try:
                        mem_bytes += child.memory_full_info().uss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            self._sys_mem_samples.append(mem_bytes / (1024.0 ** 3))
        except Exception:
            self._sys_mem_samples.append(0.0)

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
                continue

    def _stop_sampling(self):
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(1.0, 2.0 * self.sample_interval))

    def on_step_end(self, args, state, control, **kwargs):
        step = int(getattr(state, "global_step", 0) or 0)
        if self._last_step is not None and step == self._last_step:
            return
        self._last_step = step

        self.epoch_tokens += _tokens_per_step(
            self.max_seq_len,
            args=args,
            per_device_batch=self.per_device_batch,
            grad_accum=self.grad_accum,
        )
        self.step_count += 1

    def on_epoch_end(self, args, state, control, **kwargs):
        self._stop_sampling()

        if not self._cpu_samples:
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
            per_device_batch=self.per_device_batch,
            grad_accum=self.grad_accum,
        )


class MoEMetricsCallback(TrainerCallback):
    _LOSS_CHUNK = 256

    def __init__(
        self,
        eval_dataset,
        tokenizer,
        data_collator,
        early_stop_patience=EARLY_STOPPING_PATIENCE,
        early_stop_threshold=EARLY_STOPPING_THRESHOLD,
        max_seq_len=None,
        drive_bias_updates=False,
        k_reference=None,
        per_device_batch=None,
        grad_accum=None,
    ):
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.data_collator = data_collator
        self.max_seq_len = _valid_seq_len(max_seq_len)
        self.drive_bias_updates = bool(drive_bias_updates)
        self.per_device_batch = _valid_seq_len(per_device_batch)
        self.grad_accum = _valid_seq_len(grad_accum)

        self.last_train_loss = None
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

        self._k_pinned = _positive_float(k_reference)
        self._k_nominal = None
        self._k_reference = self._k_pinned
        self._k_source = "k_reference" if self._k_pinned else None
        self._warned_no_k = False
        self._warned_norm_overflow = False
        self._warned_ceiling_below_one = False

        self.step_layer_counts = {}
        self._last_step = None
        self.global_layer_counts = []
        self._collect_global = False
        self._eval_tokens = 0

        self.epoch_batch_max_vios = []

        self.best_eval_loss = float("inf")
        self.patience_counter = 0
        self.early_stop_patience = early_stop_patience
        self.early_stop_threshold = early_stop_threshold

        self._epoch_metrics_printed = False
        self._current_attention_mask = None
        self._model_input_hook = None
        self._trainer_eval_loss = None
        self._callback_eval_loss = None
        self._epoch_start_step = 0
        self._warned_no_mask = False
        self._warned_mask_mismatch = False
        self._warned_no_experts = False
        self._warned_saturated = False
        self._warned_bias_driver = False

        self._loss_sum = 0.0
        self._loss_steps = 0
        self._last_logged_step = 0
        self._pending_epoch_report = None
        self._pending_epoch_end_step = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return

        value = None
        for key in ("loss", "train_loss"):
            value = _finite_float(logs.get(key))
            if value is not None:
                break
        if value is None:
            return

        self.last_train_loss = value

        step = int(getattr(state, "global_step", 0) or 0)
        if step > self._last_logged_step:
            window = step - self._last_logged_step
            self._loss_sum += value * window
            self._loss_steps += window
            self._last_logged_step = step

        self._flush_pending_report(args, state)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        value = None
        if metrics:
            for key in ("eval_loss", "loss"):
                value = _finite_float(metrics.get(key))
                if value is not None:
                    break

        if value is not None:
            epoch = float(getattr(state, "epoch", 0.0) or 0.0)
            step = int(getattr(state, "global_step", 0) or 0)
            self._trainer_eval_loss = (step, epoch, value)
            self._correct_last_entry(epoch, value)

        self._flush_pending_report(args, state)

    def _correct_last_entry(self, epoch, value):
        if not self.metrics_history:
            return

        last = self.metrics_history[-1]
        if not self._same_epoch(last.get("epoch"), epoch, tolerance=0.05):
            return

        old = _finite_float(last.get("eval_loss"))
        if old is not None and abs(old - value) <= 1e-9:
            return

        last["eval_loss"] = value
        last["eval_loss_source"] = "trainer"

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
        self._flush_pending_report(args, state, force=True)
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
            per_device_batch=self.per_device_batch,
            grad_accum=self.grad_accum,
        )

    def on_epoch_begin(self, args, state, control, **kwargs):
        self._flush_pending_report(args, state, force=True)

        self.epoch_batch_max_vios = []
        self.step_layer_counts = {}
        self._last_step = None
        self._epoch_metrics_printed = False
        self._trainer_eval_loss = None
        self._callback_eval_loss = None
        self.last_train_loss = None
        self._loss_sum = 0.0
        self._loss_steps = 0
        self._last_logged_step = 0
        self._epoch_start_step = int(getattr(state, "global_step", 0) or 0)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        step = int(getattr(state, "global_step", 0) or 0)
        if self._last_step is not None and step == self._last_step:
            return
        self._last_step = step

        counts_by_layer = self.step_layer_counts
        self.step_layer_counts = {}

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
            self.epoch_batch_max_vios.append(float(np.mean(step_vios)))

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
            gflops = self._run_eval_pass(
                unwrapped,
                args,
                need_loss=not self._trainer_loss_is_current(state),
            )
        finally:
            self._collect_global = False
            self._current_attention_mask = None
            if was_training:
                unwrapped.train()

        self._reduce_global_counts()

        eval_loss, eval_loss_source = self._resolve_eval_loss(state)
        has_loss = eval_loss is not None and np.isfinite(eval_loss)

        end_step = int(getattr(state, "global_step", 0) or 0)
        train_loss = None
        if self._epoch_loss_complete(state):
            train_loss = self._epoch_train_loss()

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

        total_activations = sum(
            float(counts.sum()) for counts in self.global_layer_counts
        )
        denominator = self._eval_tokens * max(num_moe_layers, 1)
        measured_k = total_activations / denominator if denominator > 0 else 0.0

        n_experts_reference = max(self.n_experts_per_layer or [0])
        k_used, k_source = self._choose_k(measured_k, n_experts_reference, args, state)
        self._k_reference = k_used
        self._k_source = k_source

        max_vio_ceiling = (
            _max_vio_ceiling(n_experts_reference, k_used) if k_used else None
        )

        if max_vio_ceiling is not None and max_vio_ceiling < 1.0:
            if not self._warned_ceiling_below_one and _is_main_process(args, state):
                print(
                    "[MoEMetricsCallback] k="
                    f"{k_used:.2f} of {n_experts_reference} experts gives a "
                    f"ceiling of {max_vio_ceiling:.3f} < 1, so the normalized "
                    "MaxVIO would clip to 1.000000 for almost any routing. "
                    "Reporting 'n/a' instead (the raw MaxVIO is unaffected). "
                    f"k came from the {k_source}; pass k_reference=<dispatched "
                    "experts per token> to pin a usable scale."
                )
                self._warned_ceiling_below_one = True
            max_vio_ceiling = None

        max_vio_global_norm, overflow_global = _normalize_max_vio(
            max_vio_global, max_vio_ceiling
        )
        max_vio_batch_norm, overflow_batch = _normalize_max_vio(
            max_vio_batch if self.epoch_batch_max_vios else None,
            max_vio_ceiling,
        )

        if (overflow_global or overflow_batch) and not self._warned_norm_overflow:
            if _is_main_process(args, state):
                print(
                    "[MoEMetricsCallback] Normalized MaxVIO exceeded 1.0 and was "
                    "clipped: the router dispatched fewer experts per token than "
                    f"k={k_used:.2f}, so the realized ceiling is higher "
                    "than (n_experts - k) / k."
                )
            self._warned_norm_overflow = True

        if self.is_dynmoe:
            avg_activated = measured_k
            expert_params = (
                2 * config.moe_intermediate_size * config.hidden_size
                + config.moe_intermediate_size
                + config.hidden_size
            )
            active_params = num_moe_layers * avg_activated * expert_params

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

        metrics = {
            "epoch": state.epoch,
            "train_loss": train_loss,
            "eval_loss": eval_loss,
            "eval_loss_source": eval_loss_source,
            "gflops": gflops,
            "max_vio_global": max_vio_global,
            "max_vio_batch": max_vio_batch,
            "max_vio_global_norm": max_vio_global_norm,
            "max_vio_batch_norm": max_vio_batch_norm,
            "max_vio_k": self._k_reference,
            "max_vio_k_source": k_source,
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

        self._pending_epoch_report = metrics
        self._pending_epoch_end_step = end_step
        self._flush_pending_report(args, state)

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

    @staticmethod
    def _same_epoch(left, right, tolerance=0.02):
        try:
            left = float(left)
            right = float(right)
        except (TypeError, ValueError):
            return False
        return abs(left - right) <= tolerance

    def _resolve_eval_loss(self, state):
        epoch = float(getattr(state, "epoch", 0.0) or 0.0)

        if self._trainer_loss_is_current(state):
            _, _, trainer_value = self._trainer_eval_loss
            value = _finite_float(trainer_value)
            if value is not None:
                return value, "trainer"

        if self._callback_eval_loss is not None:
            value = _finite_float(self._callback_eval_loss)
            if value is not None:
                return value, "chunked"

        for entry in reversed(getattr(state, "log_history", []) or []):
            if not isinstance(entry, dict):
                continue
            if entry.get("eval_loss") is None:
                continue
            if entry.get("epoch") is not None and not self._same_epoch(
                entry["epoch"], epoch
            ):
                continue
            value = _finite_float(entry["eval_loss"])
            if value is not None:
                return value, "log_history"

        return None, "unavailable"

    def _trainer_loss_is_current(self, state):
        if not self._trainer_eval_loss:
            return False

        step, epoch, _ = self._trainer_eval_loss
        current_step = int(getattr(state, "global_step", 0) or 0)
        if step and current_step and int(step) == int(current_step):
            return True
        return self._same_epoch(epoch, getattr(state, "epoch", 0.0), tolerance=0.05)

    def _choose_k(self, measured_k, n_experts, args, state):
        n_experts = int(n_experts or 0)

        if self._k_pinned is not None:
            if n_experts <= 1 or self._k_pinned < n_experts:
                return float(self._k_pinned), "k_reference"
            if _is_main_process(args, state):
                print(
                    "[MoEMetricsCallback] k_reference="
                    f"{self._k_pinned:.2f} is not smaller than n_experts="
                    f"{n_experts}; ignoring it and using the measured dispatch."
                )

        nominal = _positive_float(self._k_nominal)

        if self.is_dynmoe:
            if measured_k > 0:
                return float(measured_k), "measured"
            if nominal is not None and n_experts > 1 and nominal < n_experts:
                return float(nominal), "config"
            return None, "unavailable"

        if nominal is not None and n_experts > 1 and nominal < n_experts:
            return float(nominal), "config"
        if measured_k > 0:
            return float(measured_k), "measured"
        return None, "unavailable"

    def _epoch_train_loss(self):
        if self._loss_steps <= 0:
            return None
        return float(self._loss_sum / self._loss_steps)

    def _epoch_loss_complete(self, state):
        end_step = int(getattr(state, "global_step", 0) or 0)
        return self._loss_steps > 0 and self._last_logged_step >= end_step

    def _flush_pending_report(self, args, state, force=False):
        entry = self._pending_epoch_report
        if entry is None:
            return

        end_step = int(self._pending_epoch_end_step or 0)
        current_step = int(getattr(state, "global_step", 0) or 0)

        if not force and current_step < end_step:
            return

        if entry.get("train_loss") is None:
            sure = self._loss_steps > 0 and (
                force or self._last_logged_step >= end_step
            )
            if sure:
                entry["train_loss"] = self._epoch_train_loss()
            if entry["train_loss"] is None:
                if not force:
                    return
                entry["train_loss"] = _finite_float(self.last_train_loss)

        self._pending_epoch_report = None
        self._pending_epoch_end_step = 0
        self._print_epoch_report(args, state, entry)

    def _print_epoch_report(self, args, state, metrics):
        if not _is_main_process(args, state):
            return

        def _fmt(value):
            return f"{value:8.6f}" if value is not None else "     n/a"

        train_loss = metrics.get("train_loss")
        eval_loss = metrics.get("eval_loss")
        gflops = float(metrics.get("gflops") or 0.0)
        k_value = metrics.get("max_vio_k")
        ceiling = metrics.get("max_vio_ceiling")
        avg_activated = float(metrics.get("avg_activated") or 0.0)
        active_params = float(metrics.get("active_params") or 0.0)

        k_text = f"{k_value:.2f}" if k_value else "n/a"
        ceiling_text = f"{ceiling:.3f}" if ceiling else "n/a"
        avg_routed_str = (
            f"(avg routed: {avg_activated:.2f})" if self.is_dynmoe else ""
        )

        print(f"\nEpoch {float(metrics.get('epoch', 0.0)):.2f} Metrics:")
        print(
            f" Loss          : {train_loss:8.4f}"
            if train_loss is not None
            else " Loss          :      n/a"
        )
        val_text = _fmt(eval_loss)
        print(f" Val_Loss      : {val_text}")
        print(f" GFLOPs        : {gflops:8.2f}")
        print(
            f" Active Params : {active_params:,.0f} {avg_routed_str}".rstrip()
        )

        print()
        print(f"   MaxVIO_global : {_fmt(metrics.get('max_vio_global'))}")
        print(f"   MaxVIO_batch  : {_fmt(metrics.get('max_vio_batch'))}")
        print(
            f"   MaxVIO_norm   : global {_fmt(metrics.get('max_vio_global_norm'))}"
            f" / batch {_fmt(metrics.get('max_vio_batch_norm'))}"
            f"   (k={k_text}, ceiling {ceiling_text})"
        )
        if metrics.get("max_vio_global_norm") is None:
            print(
                "                   (normalized value needs 1 <= k < "
                "n_experts/2; pass k_reference=<experts per token> to pin k)"
            )

    def _reduce_counts(self, counts_by_layer):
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

    def _run_eval_pass(self, model, args, need_loss=None):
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

        if need_loss is None:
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

        if need_loss:
            if total_loss_tokens > 0:
                self._callback_eval_loss = total_loss / total_loss_tokens
            elif _is_main_process(args, None):
                print(
                    "[MoEMetricsCallback] WARNING: could not recompute the "
                    "validation loss (no labelled tokens reached the LM head); "
                    "Val_Loss will be 'n/a' unless the Trainer's eval_loss is "
                    "available for this epoch."
                )

        if not per_batch_flops or num_batches == 0:
            return 0.0
        return per_batch_flops * num_batches / 1e9

    def _chunked_lm_loss(self, model, hidden, labels):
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

    def _routing_hook(self, module, inputs, output, layer_idx):
        if self._collect_global:
            write_global = True
        elif module.training:
            write_global = False
        else:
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
        flat = tensor.reshape(-1, tensor.shape[-1])
        flat = self._apply_token_mask(flat)
        if flat is None or flat.shape[0] == 0:
            return None

        counts = (flat > 1e-8).to(torch.float64).sum(dim=0).cpu().numpy()
        return counts, int(flat.shape[0])

    def _count_from_topk(self, indices, weights, n_experts):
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

    _K_NAMES = (
        "num_experts_per_tok",
        "num_experts_per_token",
        "num_activated_experts",
        "top_k",
        "topk",
    )

    @classmethod
    def _k_from_owner(cls, owner):
        if owner is None:
            return None
        for name in cls._K_NAMES:
            value = _positive_float(getattr(owner, name, None))
            if value is not None:
                return value
        return None

    def _resolve_k_reference(self, model, moe_layers):
        config = getattr(model, "config", None)
        owners = [config]
        if config is not None:
            for nested in ("moe", "moe_config", "moe_args", "router"):
                owners.append(getattr(config, nested, None))

        for layer in moe_layers:
            mlp = getattr(layer, "mlp", None)
            owners.append(getattr(mlp, "gate", None))
            owners.append(mlp)

        for owner in owners:
            value = self._k_from_owner(owner)
            if value is not None:
                return value
        return None

    def _attach_hooks_with_model(self, model):
        self._remove_hooks()
        if model is None:
            return

        unwrapped = model.module if hasattr(model, "module") else model

        moe_layers = self._get_moe_layers(unwrapped)
        if not moe_layers:
            print("[MoEMetricsCallback] No MoE layers found. No hooks attached.")
            return

        self._k_nominal = self._resolve_k_reference(unwrapped, moe_layers)
        if self._k_pinned is not None:
            self._k_reference = self._k_pinned
            self._k_source = "k_reference"
        elif self._k_nominal is not None:
            self._k_reference = self._k_nominal
            self._k_source = "config"
        if self._k_nominal is None and self._k_pinned is None and not self._warned_no_k:
            print(
                "[MoEMetricsCallback] k (experts per token) is missing from the "
                "argument, config and gate attributes; the normalized MaxVIO "
                "will use the measured average dispatch. Pass k_reference=<k> "
                "to pin it explicitly."
            )
            self._warned_no_k = True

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


_TOKEN_AXIS_LABEL = "# Training Tokens (M)"


def _token_tick_formatter(span):
    from matplotlib.ticker import FuncFormatter

    try:
        span = float(span)
    except (TypeError, ValueError):
        span = 0.0

    if not np.isfinite(span) or span <= 0.0:
        decimals = 2
    elif span < 2.0:
        decimals = 3
    elif span < 20.0:
        decimals = 2
    else:
        decimals = 1

    pattern = f"{{:.{decimals}f}}"
    return FuncFormatter(lambda value, _position: pattern.format(value))


def _format_x_axis(ax, label, values, token_axis=True):
    from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MaxNLocator

    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    span = float(finite.max() - finite.min()) if finite.size else 0.0

    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, min_n_ticks=4))
    if token_axis:
        ax.xaxis.set_major_formatter(_token_tick_formatter(span))
    else:
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _position: f"{value:g}")
        )
    ax.tick_params(axis="x", labelsize=9)

    try:
        ax.xaxis.set_minor_locator(AutoMinorLocator(4))
        ax.tick_params(axis="x", which="minor", length=2.5, width=0.6)
    except Exception:
        pass

    ax.set_xlabel(label, fontsize=10)


_PERCENT_METRICS = frozenset(
    ("gpu_util", "gpu_util_peak", "cpu_util", "cpu_util_peak")
)
_UNIT_INTERVAL_METRICS = frozenset(
    ("max_vio_global_norm", "max_vio_batch_norm")
)


def _autoscale_y_axis(ax, key, values):
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return

    low = float(finite.min())
    high = float(finite.max())

    if key in _PERCENT_METRICS:
        low = min(max(low, 0.0), 100.0)
        high = min(max(high, 0.0), 100.0)
    elif key in _UNIT_INTERVAL_METRICS:
        low = min(max(low, 0.0), 1.0)
        high = min(max(high, 0.0), 1.0)

    span = high - low
    pad = span * 0.08 if span > 0.0 else (abs(high) * 0.05 if high else 1.0)

    lower = low - pad
    upper = high + pad

    if key in _PERCENT_METRICS:
        lower = max(lower, 0.0)
        upper = min(upper, 100.0)
    elif key in _UNIT_INTERVAL_METRICS:
        lower = max(lower, 0.0)
        upper = min(upper, 1.0)

    if upper <= lower:
        upper = lower + (abs(lower) * 0.05 or 1.0)

    ax.set_ylim(lower, upper)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(axis="y", labelsize=9)

    try:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(axis="y", which="minor", length=2.5, width=0.6)
    except Exception:
        pass


def plot_training_comparison(
    baseline,
    dynmoe,
    output_path="training_comparison.png",
    tokens_per_step=None,
    steps_per_epoch=None,
    figsize=(22.0, 19.0),
    ncols=3,
    dpi=150,
    title="Training: DeepSeekMoE vs DeepSeekMoE + DYNMoE",
    baseline_label="Baseline training",
    dynmoe_label="DYNMoE training",
    colors=("#E69F00", "#0072B2"),
    annotate_final=True,
    show=False,
    verbose=True,
):
    _ensure_usable_mpl_backend()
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

    if tokens_per_epoch:
        x_unit, x_scale = "M", 1e6
        xlabel = _TOKEN_AXIS_LABEL
    else:
        x_unit, x_scale = "", 1.0
        xlabel = "Epoch (tokens unavailable)"

    n_panels = len(_PANEL_SPECS)
    ncols = max(1, int(ncols))
    nrows = int(np.ceil(n_panels / ncols))
    try:
        fig, axes_grid = plt.subplots(
            nrows, ncols, figsize=figsize, squeeze=False, sharex=False
        )
    except (ImportError, ValueError, RuntimeError) as exc:
        print(
            f"[monitoring] matplotlib backend {plt.get_backend()!r} is "
            f"unusable ({exc}); falling back to Agg."
        )
        plt.switch_backend("Agg")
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
        else:
            _autoscale_y_axis(
                ax,
                key,
                np.concatenate([values for _, values in panel_series.values()]),
            )

        _format_x_axis(
            ax,
            xlabel,
            (
                np.concatenate([xs for xs, _ in panel_series.values()])
                if panel_series
                else np.asarray([], dtype=float)
            ),
            token_axis=bool(tokens_per_epoch),
        )

    for ax in axes[n_panels:]:
        ax.set_visible(False)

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
        "xlabel": xlabel,
        "output_path": output_path,
    }


_MAX_VIO_METRICS = (
    "max_vio_global",
    "max_vio_batch",
    "max_vio_global_norm",
    "max_vio_batch_norm",
)


def _print_metric_table(metric_keys, by_metric, models):
    print("=" * 108)
    print(
        f"{'metric':<28s}{'model':<30s}"
        f"{'first':>12s}{'final':>12s}{'min':>12s}{'max':>12s}"
    )
    print("-" * 108)

    for key in metric_keys:
        for model in models:
            row = by_metric.get(key, {}).get(model)
            if row is None:
                continue
            print(
                f"{row['panel']:<28s}{row['model']:<30s}"
                f"{row['first']:>12.4g}{row['final']:>12.4g}"
                f"{row['min']:>12.4g}{row['max']:>12.4g}"
            )

    print("=" * 108)


def print_monitoring_summary(result):
    summary = result.get("summary") or []
    if not summary:
        print("No monitoring metrics to summarise.")
        return

    models = list(dict.fromkeys(row["model"] for row in summary))
    by_metric = {}
    for row in summary:
        by_metric.setdefault(row["metric"], {})[row["model"]] = row

    ordered = [spec[0] for spec in _PANEL_SPECS if spec[0] in by_metric]
    vio_keys = [key for key in ordered if key in _MAX_VIO_METRICS]
    other_keys = [key for key in ordered if key not in _MAX_VIO_METRICS]

    print("\nTraining monitoring comparison")

    if vio_keys:
        print()
        _print_metric_table(vio_keys, by_metric, models)

    if other_keys:
        print()
        print("Training loss, compute and resource peaks")
        _print_metric_table(other_keys, by_metric, models)

    if result.get("tokens_per_epoch"):
        print(f"tokens/epoch: {result['tokens_per_epoch']:,.0f}")
    print(
        "Note: one point per epoch (the callbacks record at epoch end); "
        "increase NUM_EPOCHS_FT for a denser curve."
    )


plot_comparison = plot_training_comparison