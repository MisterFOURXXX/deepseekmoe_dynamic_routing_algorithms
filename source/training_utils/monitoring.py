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

from ..memory_utils import process_tree_pss_gb
from ..precision_utils import all_reduce_sum_tensor, broadcast_tensor, distributed_info
from .routing_metrics import (
    active_parameter_summary, analytical_forward_flops, counts_from_gate_output,
    format_float_list, format_int_list, get_moe_layers, layer_n_experts,
    max_vio_tensor, mean_max_vio, per_layer_max_vio,
)


def _unwrap(model):
    return model.module if hasattr(model, 'module') else model

from .config import (
    MAX_SEQ_LEN,
    PER_DEVICE_BATCH,
    GRAD_ACCUM,
    world_size,
)


def _ensure_usable_mpl_backend():
    """
    Drop ``MPLBACKEND`` when it names a backend that is not installed.

    Colab and IPython export
    ``MPLBACKEND=module://matplotlib_inline.backend_inline`` to the kernel and
    to every process it spawns.  In a virtualenv where ``matplotlib_inline``
    is not installed, ``import matplotlib`` then aborts before any user code
    runs::

        ValueError: Key backend: 'module://matplotlib_inline.backend_inline'
        is not a valid value for backend

    Looking up the *full* dotted path matters: ``find_spec`` imports the
    package ``__init__`` first, so a backend whose package exists but whose
    dependency is missing (``matplotlib_inline`` without ``IPython``) is
    detected here instead of dying later inside ``plt.subplots()`` with
    ``ModuleNotFoundError: No module named 'IPython'``.

    This runs at import time (and again before plotting) so that importing
    any part of this module repairs the environment for everything that
    imports matplotlib afterwards.  Removing the variable lets matplotlib
    pick a real backend (Agg in a headless process) instead of crashing the
    whole run.  When the backend really is usable (a notebook) nothing is
    changed.
    """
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


# Run the guard at import time: a Colab kernel exports MPLBACKEND to child
# interpreters even when they cannot import that backend module.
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
    """
    Resolve the sequence length used by the current run.

    Priority:
      1. explicit callback argument
      2. MAX_SEQ_LEN environment variable
      3. args.max_seq_length / args.max_length / ...
      4. config.MAX_SEQ_LEN
      5. model.config.max_position_embeddings / ...
      6. tokenizer.model_max_length
      7. 512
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


def _runtime_batch_shape(args=None, per_device_batch=None, grad_accum=None):
    """
    ``(per_device_batch, world_size, grad_accum)`` actually used by the run.

    The explicit ``per_device_batch`` / ``grad_accum`` passed by the training
    script win. Otherwise ``args`` is used, and the module-level constants from
    ``.config`` are only the last fallback: the notebook sets ``GRAD_ACCUM``
    once, but the Trainer may run with a different effective accumulation (or
    on a different number of ranks). This keeps ``tokens_per_step``,
    ``Tokens/s`` and the token axis of the plots consistent with the step
    counts the Trainer actually reports.
    """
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
    """Tokens consumed by one optimizer step (padded length, i.e. an upper bound)."""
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
    per_device_batch=None,
    grad_accum=None,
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
    """Unified per-layer MaxVio, delegating to :mod:`routing_metrics`.

    ``K_l = sum_i c_{l,i}`` and
    ``MaxVio_l = max_i |c_{l,i} - K_l / E_l| / K_l``.
    Kept as a private compatibility wrapper; training and evaluation use the
    shared helpers directly.
    """
    from .routing_metrics import max_vio_from_counts

    return max_vio_from_counts(counts)


def _max_vio_ceiling(n_experts, k):
    """
    Largest value Eq. (4) can return for a top-k router on ``n_experts``.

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


def _positive_float(value):
    """``float(value)`` when it is a finite positive number, else ``None``."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value) or value <= 0.0:
        return None
    return value


def _finite_float(value):
    """``float(value)`` when it is finite (zero allowed), else ``None``.

    Losses use this instead of ``_positive_float``: a cross-entropy of exactly
    0.0 is legal (and, at the time of writing, a plausible sign that a
    label-shift is wrong), so it must be reported rather than dropped.
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value) or value < 0.0:
        return None
    return value


def _normalize_max_vio(value, ceiling):
    """
    ``MaxVIO / ceiling`` clipped to [0, 1], or ``None`` when undefined.

    The ceiling ``(n_experts - k) / k`` is a property of the router shape, not
    of the batch, so normalizing the already-averaged value is identical to
    averaging the per-layer ratios:

        mean_layers(MaxVIO_l) / ceiling == mean_layers(MaxVIO_l / ceiling)

    Doing it here means the normalized value exists for every epoch, including
    epoch 0 of a dynamic router whose ``k`` is only known after the validation
    pass. ``overflow`` is reported so a dispatch sparser than ``k`` can be
    flagged instead of silently clipped.
    """
    if ceiling is None or ceiling <= 0.0:
        return None, False
    if value is None or not np.isfinite(value):
        return None, False

    ratio = float(value) / float(ceiling)
    return float(min(max(ratio, 0.0), 1.0)), bool(ratio > 1.0)


def _mean_max_vio(per_layer_counts):
    """Mean of unified per-layer MaxVio values (empty layers skipped)."""
    return mean_max_vio(per_layer_counts)


class _GpuSampler:
    """
    Per-device GPU utilisation and used memory for any number of GPUs.

    NVML (module ``pynvml``, shipped by both ``nvidia-ml-py`` and the
    deprecated ``pynvml`` package) is preferred because a sample costs
    microseconds and therefore does not perturb the step it measures.
    ``nvidia-smi`` is only a fallback: spawning a process on a timer burns CPU
    and serialises against the driver.

    Device discovery is dynamic:

      * the NVML handles are matched to the CUDA devices visible to this
        process by UUID, so ``CUDA_VISIBLE_DEVICES`` ordering is respected;
      * if UUID matching is impossible, all NVML devices are used and the
        labels are ``gpu:<index>``;
      * ``refresh()`` re-discovers the set (called once per epoch), so a change
        in visible devices between epochs does not corrupt the metrics.

    ``sample()`` returns ``{label: (util_pct, mem_gb)}``; per-device failures
    are skipped instead of aborting the sample.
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

    # ── discovery ──────────────────────────────────────────────────────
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

    # ── sampling ───────────────────────────────────────────────────────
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

    Why a sampling thread
    ---------------------
    Sampling once per ``on_step_end`` measured only the few instants where the
    optimizer stepped, and ``psutil.cpu_percent(interval=None)`` returns ``0.0``
    on its first call in a thread, so every epoch used to open with one bogus
    0 % CPU sample. Here a daemon thread samples every ``sample_interval``
    seconds from ``on_epoch_begin`` to ``on_epoch_end``:

      * ``cpu_pct`` / ``cpu_pct_peak``
                       mean and worst 0.5 s window of
                       ``psutil.cpu_percent(interval=None)``. The value is
                       system-wide over all logical cores; multiply by
                       ``psutil.cpu_count()/100`` for busy-core count.
      * ``gpu_util`` / ``gpu_util_peak``
                       mean and peak NVML utilisation. The aggregate mean is
                       the mean of the per-device means; the aggregate peak is
                       the busiest device at its busiest moment.
      * ``gpu_mem_gb`` / ``gpu_mem_gb_peak``
                       mean and peak resident GPU memory. Same aggregation.
      * ``sys_mem_gb`` / ``sys_mem_gb_peak``
                       mean and peak system RAM in use.
      * ``tokens_per_sec``
                       tokens of the epoch over wall time, where the token
                       count is ``steps x tokens_per_step`` (padded length, so
                       a slight upper bound on real tokens).

    Per-device detail is written to ``stats["gpus"]`` as
    ``{label: {util_mean, util_peak, mem_mean_gb, mem_peak_gb}}``.

    Sampling intervals are approximately equal (``Event.wait``), so the plain
    mean is the time-weighted mean. Sampling stops when the training epoch
    ends, so the validation pass in ``MoEMetricsCallback.on_epoch_end`` is not
    included in these numbers. In distributed runs only rank 0 writes and
    prints, and NVML reports every GPU visible on rank 0's node.
    """

    def __init__(self, max_seq_len=None, sample_interval=0.5,
                 per_device_batch=None, grad_accum=None):
        self.max_seq_len = _valid_seq_len(max_seq_len)
        self.sample_interval = max(0.05, float(sample_interval))
        # Explicit batch shape from the training script (``PER_DEVICE_BATCH`` /
        # ``GRAD_ACCUM``); ``None`` keeps resolving it from ``args``/config.
        self.per_device_batch = _valid_seq_len(per_device_batch)
        self.grad_accum = _valid_seq_len(grad_accum)
        self.epoch_start_time = None
        self.epoch_tokens = 0
        self.resource_metrics = []
        self.step_count = 0
        self._last_step = None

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
        # Process-tree PSS (not summed RSS/system-wide used memory).
        self._sys_mem_samples.append(float(process_tree_pss_gb()))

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
        """
        Count one *optimizer* step's tokens.

        ``Trainer`` calls ``on_step_end`` for **every micro-batch** of a
        gradient-accumulation cycle; ``state.global_step`` only advances on the
        step that actually updates the weights. Counting per callback would
        multiply the token total (and ``Tokens/s``) by the accumulation factor,
        so only a changed ``global_step`` is counted.
        """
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
            per_device_batch=self.per_device_batch,
            grad_accum=self.grad_accum,
        )


class MoEMetricsCallback(TrainerCallback):
    """Routing metrics for fixed Top-K and DYNMoE models.

    The callback keeps the original print/table format (``Epoch ... Metrics``
    and the ``Training Results Summary`` table) and extends it with the
    hard-pruning fields required by the revised approach:

    * per-layer ``E_l`` and per-layer average active ``k_l``;
    * exact total/active parameter counts from actual expert shapes;
    * one unified MaxVio definition, computed per MoE layer and then averaged.

    Routing counts are accumulated on the GPU.  Materialising them to CPU only
    happens at logging/audit boundaries (``on_step_end`` / ``on_epoch_end``).
    """

    # Tokens per LM-head chunk; keeps logits ~100 MB instead of B*S*V.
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
        self.avg_k_l_values = []
        self.active_params_values = []
        self.experts_per_layer_values = []
        self.final_model_summary = None

        self.hooks = []
        self.gates = []
        self.n_experts_per_layer = []
        self.is_dynmoe = None

        self._k_pinned = _positive_float(k_reference)
        self._k_nominal = None
        self._k_reference = self._k_pinned
        self._k_source = "k_reference" if self._k_pinned else None
        self._warned_no_k = False
        self._warned_ceiling_below_one = False

        # Training: one GPU accumulator per optimizer step.
        self.step_layer_counts = {}
        self._last_step = None
        # Validation: one GPU accumulator per MoE layer for the eval pass.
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
        self._warned_no_experts = False
        self._warned_saturated = False
        self._warned_bias_driver = False

        self._loss_sum = 0.0
        self._loss_steps = 0
        self._last_logged_step = 0
        self._pending_epoch_report = None
        self._pending_epoch_end_step = 0

    # -- trainer hooks -----------------------------------------------------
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
            # Still accumulating micro-batches for the same optimizer step.
            return
        self._last_step = step

        counts_by_layer = self.step_layer_counts
        self.step_layer_counts = {}
        if not counts_by_layer:
            return

        reduced = self._reduce_layer_tensors(counts_by_layer)
        if reduced:
            # Compute all layer MaxVios on-device and synchronise once per
            # optimizer step instead of once per layer.
            layer_vios = torch.stack(
                [max_vio_tensor(reduced[layer_idx]) for layer_idx in sorted(reduced)]
            )
            self.epoch_batch_max_vios.append(float(layer_vios.mean().item()))

        if self.drive_bias_updates and self.is_dynmoe:
            for gate in self.gates:
                if hasattr(gate, "update_loss_free_bias"):
                    gate.update_loss_free_bias()

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if model is None or self._epoch_metrics_printed:
            return

        unwrapped = _unwrap(model)
        moe_layers = get_moe_layers(unwrapped)
        if not moe_layers:
            if _is_main_process(args, state):
                print("[MoEMetricsCallback] No MoE layers found; skipping metrics.")
            return

        config = unwrapped.config
        device = next(unwrapped.parameters()).device
        self.global_layer_counts = [
            torch.zeros(layer_n_experts(layer), dtype=torch.float64, device=device)
            for layer in moe_layers
        ]
        self._eval_tokens = 0
        self.step_layer_counts = {}

        was_training = unwrapped.training
        unwrapped.eval()
        self._collect_global = True
        try:
            # The callback performs its own validation pass to collect routing
            # counts; it computes chunked loss in that same pass (no second
            # model(labels=...) call inside the callback).
            self._run_eval_pass(unwrapped, args, need_loss=True)
        finally:
            self._collect_global = False
            self._current_attention_mask = None
            if was_training:
                unwrapped.train()

        self._reduce_global_counts(unwrapped)

        eval_loss, eval_loss_source = self._resolve_eval_loss(state)
        eval_loss = self._broadcast_eval_loss(eval_loss, device)
        if eval_loss is not None and np.isfinite(eval_loss):
            eval_loss_source = eval_loss_source if eval_loss_source != "unavailable" else "callback"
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

        per_layer_max_vios = per_layer_max_vio(self.global_layer_counts)
        max_vio_global = mean_max_vio(self.global_layer_counts)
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

        eval_tokens = max(int(self._eval_tokens), 0)
        per_layer_E = [int(len(c)) for c in self.global_layer_counts]
        num_moe_layers = len(self.global_layer_counts)
        avg_k_per_layer = [
            (float(c.sum()) / float(eval_tokens)) if eval_tokens > 0 else 0.0
            for c in self.global_layer_counts
        ]
        measured_k = float(np.mean(avg_k_per_layer)) if avg_k_per_layer else 0.0

        # Token-weighted aggregate (same value as the mean when every layer
        # sees every token; kept separately for the original print format).
        total_activations = sum(float(c.sum()) for c in self.global_layer_counts)
        denominator = eval_tokens * max(num_moe_layers, 1)
        measured_k_token_weighted = total_activations / denominator if denominator > 0 else 0.0

        self._k_reference = measured_k
        self._k_source = "measured"

        # Normalization uses the actual per-layer E_l and k_l.  No silent
        # clipping: variable-k DYNMoE can legitimately exceed the fixed-k bound.
        ceilings = []
        global_norm_terms = []
        for layer_idx, (counts, e_l, k_l) in enumerate(
            zip(self.global_layer_counts, per_layer_E, avg_k_per_layer)
        ):
            if e_l > 1 and 0.0 < k_l < float(e_l):
                ceiling = (float(e_l) - k_l) / k_l
                ceilings.append(ceiling)
                global_norm_terms.append(per_layer_max_vios[layer_idx] / ceiling)
        max_vio_ceiling = float(np.mean(ceilings)) if ceilings else None
        max_vio_global_norm = (
            float(np.mean(global_norm_terms)) if global_norm_terms else None
        )
        max_vio_batch_norm = (
            float(max_vio_batch / max_vio_ceiling)
            if max_vio_ceiling is not None and max_vio_ceiling > 0.0
            else None
        )

        # Exact active parameters from actual per-expert shapes.
        active_summary = active_parameter_summary(
            unwrapped,
            avg_k_per_layer=avg_k_per_layer,
            counts_per_layer=self.global_layer_counts,
        )
        active_params = int(active_summary["active_params"])
        total_params = int(active_summary["total_params"])
        seq_len = self.max_seq_len or 1
        gflops = analytical_forward_flops(
            active_params, eval_tokens, config, seq_len
        ) / 1e9

        # Same value for fixed Top-K and variable-k DYNMoE: total routed
        # assignments divided by (valid tokens * MoE layers).
        avg_activated = measured_k_token_weighted
        if self.is_dynmoe:
            n_experts = max(per_layer_E or [0])
            if (
                not self._warned_saturated
                and n_experts > 0
                and avg_activated >= n_experts - 1e-6
            ):
                if _is_main_process(args, state):
                    print(
                        "[MoEMetricsCallback] WARNING: the dynamic gate looks "
                        f"saturated (avg routed {avg_activated:.2f} of {n_experts} "
                        "experts per token). Check the gate active-mask output."
                    )
                self._warned_saturated = True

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
            "max_vio_k": measured_k,
            "max_vio_k_source": "measured",
            "max_vio_ceiling": max_vio_ceiling,
            "avg_activated": avg_activated,
            "avg_k_l": measured_k,
            "avg_k_per_layer": avg_k_per_layer,
            "per_layer_max_vio": per_layer_max_vios,
            "experts_per_layer": per_layer_E,
            "active_params": active_params,
            "total_params": total_params,
            "eval_tokens": int(eval_tokens),
        }

        self.metrics_history.append(metrics)
        self.max_vio_values.append(max_vio_global)
        self.batch_max_vio_values.append(max_vio_batch)
        self.max_vio_norm_values.append(max_vio_global_norm)
        self.batch_max_vio_norm_values.append(max_vio_batch_norm)
        self.gflops_values.append(gflops)
        self.avg_k_l_values.append(measured_k)
        self.active_params_values.append(active_params)
        self.experts_per_layer_values.append(per_layer_E)
        self._epoch_metrics_printed = True

        self._pending_epoch_report = metrics
        self._pending_epoch_end_step = end_step
        self._flush_pending_report(args, state)

        # Broadcast metrics from rank 0 so every rank makes the same early-stop
        # decision even when validation was sharded.
        self._broadcast_metrics(metrics, device)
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

    # -- distributed helpers ----------------------------------------------
    def _reduce_layer_tensors(self, counts_by_layer):
        if not counts_by_layer:
            return {}
        first = next(iter(counts_by_layer.values()))
        device = first.device
        layer_indices = sorted(counts_by_layer)
        max_e = max(int(counts_by_layer[i].numel()) for i in layer_indices)
        stacked = torch.zeros((len(layer_indices), max_e), dtype=torch.float64, device=device)
        for pos, layer_idx in enumerate(layer_indices):
            c = counts_by_layer[layer_idx].to(device=device, dtype=torch.float64)
            stacked[pos, : c.numel()] = c
        stacked = all_reduce_sum_tensor(stacked)
        return {
            layer_idx: stacked[pos, : int(counts_by_layer[layer_idx].numel())]
            for pos, layer_idx in enumerate(layer_indices)
        }

    def _reduce_global_counts(self, model=None):
        if not self.global_layer_counts:
            return
        device = self.global_layer_counts[0].device
        max_e = max(int(c.numel()) for c in self.global_layer_counts)
        stacked = torch.zeros((len(self.global_layer_counts), max_e), dtype=torch.float64, device=device)
        for idx, counts in enumerate(self.global_layer_counts):
            c = counts.to(device=device, dtype=torch.float64)
            stacked[idx, : c.numel()] = c
        stacked = all_reduce_sum_tensor(stacked)
        # Token counts were already all-reduced once in _run_eval_pass.
        self.global_layer_counts = [
            stacked[idx, : int(counts.numel())].detach().cpu().numpy().astype(np.float64, copy=True)
            for idx, counts in enumerate(self.global_layer_counts)
        ]

    def _broadcast_eval_loss(self, eval_loss, device):
        if not distributed_info()[0]:
            return eval_loss
        tensor = torch.tensor(
            [float(eval_loss) if eval_loss is not None and np.isfinite(eval_loss) else float("nan")],
            dtype=torch.float64,
            device=device,
        )
        tensor = broadcast_tensor(tensor, src=0)
        value = float(tensor.item())
        return value if np.isfinite(value) else eval_loss

    def _broadcast_metrics(self, metrics, device):
        if not distributed_info()[0]:
            return
        keys = ("max_vio_global", "max_vio_batch", "avg_k_l", "active_params")
        values = []
        for key in keys:
            value = metrics.get(key)
            values.append(float(value) if value is not None and np.isfinite(float(value)) else float("nan"))
        tensor = torch.tensor(values, dtype=torch.float64, device=device)
        tensor = broadcast_tensor(tensor, src=0)
        vals = tensor.detach().cpu().tolist()
        for key, value in zip(keys, vals):
            if np.isfinite(value):
                metrics[key] = int(round(value)) if key == "active_params" else float(value)
        if np.isfinite(vals[0]):
            metrics["max_vio_global"] = float(vals[0])
        if np.isfinite(vals[1]):
            metrics["max_vio_batch"] = float(vals[1])
        if np.isfinite(vals[2]):
            metrics["avg_k_l"] = float(vals[2])

    # -- loss / evaluation -------------------------------------------------
    @staticmethod
    def _same_epoch(left, right, tolerance=0.02):
        try:
            left = float(left)
            right = float(right)
        except (TypeError, ValueError):
            return False
        return abs(left - right) <= tolerance

    def _resolve_eval_loss(self, state):
        if self._trainer_loss_is_current(state):
            _, _, trainer_value = self._trainer_eval_loss
            value = _finite_float(trainer_value)
            if value is not None:
                return value, "trainer"
        if self._callback_eval_loss is not None:
            value = _finite_float(self._callback_eval_loss)
            if value is not None:
                return value, "chunked"
        epoch = float(getattr(state, "epoch", 0.0) or 0.0)
        for entry in reversed(getattr(state, "log_history", []) or []):
            if not isinstance(entry, dict) or entry.get("eval_loss") is None:
                continue
            if entry.get("epoch") is not None and not self._same_epoch(entry["epoch"], epoch):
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

    def _epoch_train_loss(self):
        if self._loss_steps <= 0:
            return None
        return float(self._loss_sum / self._loss_steps)

    def _epoch_loss_complete(self, state):
        end_step = int(getattr(state, "global_step", 0) or 0)
        return self._loss_steps > 0 and self._last_logged_step >= end_step

    def _run_eval_pass(self, model, args, need_loss=True):
        device = next(model.parameters()).device
        batch_size = int(getattr(args, "per_device_eval_batch_size", 8) or 8)
        batch_size = max(1, batch_size)

        dataset = self.eval_dataset
        initialized, rank, world, _ = distributed_info()
        if initialized and world > 1 and hasattr(dataset, "select"):
            # Shard validation so each rank only evaluates its own slice.
            indices = list(range(rank, len(dataset), world))
            dataset = dataset.select(indices)

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=self.data_collator,
            shuffle=False,
        )

        backbone = getattr(model, "model", None) or model
        total_loss = torch.zeros((), dtype=torch.float64, device=device)
        total_loss_tokens = torch.zeros((), dtype=torch.float64, device=device)
        eval_tokens_t = torch.zeros((), dtype=torch.float64, device=device)

        with torch.no_grad():
            for batch in dataloader:
                batch = {
                    key: value.to(device)
                    for key, value in batch.items()
                    if isinstance(value, torch.Tensor)
                }
                labels = batch.get("labels")
                inputs = {key: value for key, value in batch.items() if key != "labels"}
                self._current_attention_mask = inputs.get("attention_mask")

                outputs = backbone(**inputs, use_cache=False, return_dict=True)
                hidden = getattr(outputs, "last_hidden_state", None)
                if hidden is None and isinstance(outputs, torch.Tensor):
                    hidden = outputs

                if self._collect_global:
                    mask = self._current_attention_mask
                    if mask is not None:
                        eval_tokens_t = eval_tokens_t + mask.to(dtype=torch.bool).to(torch.float64).sum()
                    elif "input_ids" in inputs:
                        eval_tokens_t = eval_tokens_t + float(inputs["input_ids"].numel())

                if need_loss and labels is not None and hidden is not None:
                    loss_part, tokens_part = self._chunked_lm_loss(model, hidden, labels)
                    total_loss = total_loss + loss_part
                    total_loss_tokens = total_loss_tokens + tokens_part

                del outputs, hidden

        if self._collect_global:
            eval_tokens_t = all_reduce_sum_tensor(eval_tokens_t)
            self._eval_tokens = int(round(float(eval_tokens_t.item())))
        if need_loss:
            total_loss = all_reduce_sum_tensor(total_loss)
            total_loss_tokens = all_reduce_sum_tensor(total_loss_tokens)
            denom = float(total_loss_tokens.item())
            if denom > 0.0:
                self._callback_eval_loss = float(total_loss.item()) / denom

    def _chunked_lm_loss(self, model, hidden, labels):
        """Chunked shifted cross-entropy without materialising B*S*V logits."""
        lm_head = getattr(model, "lm_head", None)
        device = hidden.device
        zero = torch.zeros((), dtype=torch.float64, device=device)
        if lm_head is None:
            return zero, zero

        loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=-100)
        total_loss = zero
        total_tokens = zero

        batch_size, seq_len = labels.shape[0], labels.shape[1]
        chunk = max(1, int(self._LOSS_CHUNK))
        for row in range(batch_size):
            row_hidden = hidden[row]
            row_labels = labels[row].reshape(seq_len)
            for start in range(0, max(seq_len - 1, 0), chunk):
                end = min(start + chunk, seq_len - 1)
                if end <= start:
                    break
                logits = lm_head(row_hidden[start:end]).float()
                targets = row_labels[start + 1 : end + 1]
                total_loss = total_loss + loss_fct(logits, targets).to(torch.float64)
                total_tokens = total_tokens + (targets != -100).sum().to(torch.float64)
        return total_loss, total_tokens

    # -- reporting ---------------------------------------------------------
    def _flush_pending_report(self, args, state, force=False):
        entry = self._pending_epoch_report
        if entry is None:
            return
        end_step = int(self._pending_epoch_end_step or 0)
        current_step = int(getattr(state, "global_step", 0) or 0)
        if not force and current_step < end_step:
            return
        if entry.get("train_loss") is None:
            sure = self._loss_steps > 0 and (force or self._last_logged_step >= end_step)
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
        avg_routed_str = f"(avg routed: {avg_activated:.2f})" if self.is_dynmoe else ""

        print(f"\nEpoch {float(metrics.get('epoch', 0.0)):.2f} Metrics:")
        print(
            f" Loss          : {train_loss:8.4f}"
            if train_loss is not None
            else " Loss          :      n/a"
        )
        val_text = _fmt(eval_loss)
        print(f" Val_Loss      : {val_text}")
        print(f" GFLOPs        : {gflops:8.2f}")
        print(f" Active Params : {active_params:,.0f} {avg_routed_str}".rstrip())

        print()
        print(f"   MaxVIO_global : {_fmt(metrics.get('max_vio_global'))}")
        print(f"   MaxVIO_batch  : {_fmt(metrics.get('max_vio_batch'))}")
        print(
            f"   MaxVIO_norm   : global {_fmt(metrics.get('max_vio_global_norm'))}"
            f" / batch {_fmt(metrics.get('max_vio_batch_norm'))}"
            f"   (k={k_text}, ceiling {ceiling_text})"
        )
        print(f"   E_l per layer : {format_int_list(metrics.get('experts_per_layer') or [])}")
        print(
            "   Avg active k_l: "
            f"mean {float(metrics.get('avg_k_l') or 0.0):.2f}  "
            f"per-layer {format_float_list(metrics.get('avg_k_per_layer') or [])}"
        )

    # -- hooks / expert bookkeeping ---------------------------------------
    def _routing_hook(self, module, inputs, output, layer_idx):
        if not self._collect_global and not module.training:
            return
        n_experts = self.n_experts_per_layer[layer_idx] if layer_idx < len(self.n_experts_per_layer) else layer_n_experts(module)
        if n_experts <= 0:
            if not self._warned_no_experts:
                print(
                    "[MoEMetricsCallback] Could not determine n_routed_experts for "
                    "a gate; its routing counts are skipped."
                )
                self._warned_no_experts = True
            return

        try:
            counts, _valid = counts_from_gate_output(
                output, n_experts, valid_token_mask=self._current_attention_mask
            )
        except TypeError:
            return
        counts = counts.detach().to(dtype=torch.float64)
        if counts.numel() != n_experts:
            return

        if self._collect_global:
            if layer_idx < len(self.global_layer_counts):
                self.global_layer_counts[layer_idx].add_(counts.to(self.global_layer_counts[layer_idx].device))
        else:
            if layer_idx in self.step_layer_counts:
                self.step_layer_counts[layer_idx].add_(counts.to(self.step_layer_counts[layer_idx].device))
            else:
                self.step_layer_counts[layer_idx] = counts.clone()

    def _apply_token_mask(self, flat):
        # Kept for backwards compatibility; the gate contract already carries
        # valid_token_mask and hard_mask zeros for padding.
        mask = self._current_attention_mask
        if mask is None:
            return flat
        mask = mask.reshape(-1)
        if mask.numel() != flat.shape[0]:
            return flat
        return flat[mask.to(device=flat.device, dtype=torch.bool)]

    def _capture_model_inputs(self, module, args, kwargs):
        attention_mask = kwargs.get("attention_mask")
        if attention_mask is None and len(args) > 1:
            attention_mask = args[1]
        self._current_attention_mask = attention_mask

    def _get_moe_layers(self, model):
        return get_moe_layers(model)

    @staticmethod
    def _n_experts_of(layer):
        return layer_n_experts(layer)

    def _resolve_k_reference(self, model, moe_layers):
        config = getattr(model, "config", None)
        for name in ("num_experts_per_tok", "max_active_k"):
            value = _positive_float(getattr(config, name, None))
            if value is not None:
                return value
        return None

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
        unwrapped = _unwrap(model)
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

        self._model_input_hook = unwrapped.register_forward_pre_hook(
            self._capture_model_inputs, with_kwargs=True
        )
        # ``get_moe_layers`` returns the MoE FFN modules themselves (each has
        # ``.gate`` and ``.experts``), not the enclosing decoder layers.
        self.is_dynmoe = any(
            hasattr(getattr(layer, "gate", None), "thresholds") for layer in moe_layers
        )
        self.gates = []
        self.n_experts_per_layer = []
        for idx, layer in enumerate(moe_layers):
            gate = layer.gate
            self.gates.append(gate)
            self.n_experts_per_layer.append(layer_n_experts(layer))
            hook = gate.register_forward_hook(
                lambda m, i, o, idx=idx: self._routing_hook(m, i, o, idx)
            )
            self.hooks.append(hook)

        if (
            self.is_dynmoe
            and not self.drive_bias_updates
            and not self._warned_bias_driver
        ):
            print(
                "[MoEMetricsCallback] Monitoring is read-only: router bias "
                "updates are left to AdaptiveExpertTuningCallback."
            )
            self._warned_bias_driver = True

        kind = "DYNMoE" if self.is_dynmoe else "standard DeepSeekMoE (Top-K)"
        print(f"[MoEMetricsCallback] Attached {len(self.hooks)} hooks for {kind}")

    def refresh_after_compaction(self, model):
        """Drop stale hooks and slice accumulated counts to the new E_l."""
        unwrapped = _unwrap(model)
        old_counts = list(getattr(self, "global_layer_counts", None) or [])
        retained = getattr(getattr(unwrapped, "config", None), "active_expert_ids", None)
        self._remove_hooks()
        self._attach_hooks_with_model(unwrapped)
        new_counts = []
        for idx, old in enumerate(old_counts):
            arr = np.asarray(old, dtype=np.float64).ravel()
            ids = None
            if retained is not None and idx < len(retained):
                try:
                    ids = [int(i) for i in retained[idx]]
                except (TypeError, ValueError):
                    ids = None
            if ids is not None and all(0 <= i < arr.size for i in ids):
                new_counts.append(arr[ids].copy())
                continue
            if idx < len(self.n_experts_per_layer) and arr.size == self.n_experts_per_layer[idx]:
                new_counts.append(arr.copy())
        self.global_layer_counts = new_counts
        self.step_layer_counts = {}
        self._last_step = None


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


_TOKEN_AXIS_LABEL = "# Training Tokens (M)"


def _token_tick_formatter(span):
    """
    x-tick formatter for a token axis already expressed in millions.

    The number of decimals follows the visible span, so a 0.5 M window and a
    500 M window both get readable labels instead of a single ``0``-``1``
    pair or a run of identically rounded values.
    """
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
    """
    Give one panel its own x-axis label and tick layout.

    ``values`` are the x coordinates already scaled for display (millions of
    tokens when ``token_axis`` is true). Locators are created per axis, so a
    short run still gets several fine-grained ticks instead of the single
    ``0``-``1`` pair a shared/default locator produces.
    """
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
        # Minor ticks are cosmetic; never fail a plot over them.
        pass

    ax.set_xlabel(label, fontsize=10)


_PERCENT_METRICS = frozenset(
    ("gpu_util", "gpu_util_peak", "cpu_util", "cpu_util_peak")
)
_UNIT_INTERVAL_METRICS = frozenset(
    ("max_vio_global_norm", "max_vio_batch_norm")
)


def _autoscale_y_axis(ax, key, values):
    """
    Fit one panel's vertical axis to its own data.

    A fixed window (``0..100`` for GPU/CPU usage, ``0..1.05`` for normalized
    MaxVIO) squashes a real signal -- GPU usage roaming 43-100 %, or a
    normalized MaxVIO around 0.03 -- into a flat line. Every panel therefore
    pads its own minimum and maximum by 8 % of the visible span, while the
    documented domain is preserved where one exists: percentages and the
    normalized MaxVIO stay non-negative and inside their upper bound.
    """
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
        # Minor ticks are cosmetic; never fail a plot over them.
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
    """Plot the fourteen training metrics for baseline vs DYNMoE.

    Parameters
    ----------
    baseline, dynmoe
        Run directory (``OUTPUT_BASELINE`` / ``OUTPUT_DYNMOE_ROUTING``), a
        metrics JSON path, or the callback objects themselves.
    tokens_per_step
        Tokens per optimizer step. Optional: the JSON files already store it,
        and it is only needed for runs produced before this feature existed.
    steps_per_epoch
        Optional override; otherwise taken from the JSON payload.
    ncols
        Panels per row (default 3). The 14 metrics therefore occupy five
        rows, the last one partly filled.

    Notes
    -----
    Every panel is drawn on its own scale: the horizontal axis is
    ``# Training Tokens (M)`` (labelled on all panels) and both axes are
    autoscaled from that panel's own data, so a metric that varies inside a
    narrow band (e.g. GPU usage) is not flattened by a fixed window.
    """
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

    # Every panel's horizontal axis is reported in millions of training
    # tokens. The unit is fixed (not chosen from the largest run) so two
    # runs, or two figures, never end up on different scales; each panel
    # still gets its own locator from _format_x_axis.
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
        # The configured backend module exists but cannot be loaded (e.g. the
        # Colab inline backend without IPython).  Rendering still works on Agg.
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
        else:
            # Scale each panel to its own data: the fixed windows used before
            # (0..100 for usage, 0..1.05 for normalized MaxVIO) flattened the
            # very variation the plots exist to show, e.g. GPU usage.
            _autoscale_y_axis(
                ax,
                key,
                np.concatenate([values for _, values in panel_series.values()]),
            )

        # Label the token axis on *every* panel, not only the bottom row, so
        # any single panel can be read without looking at its neighbours.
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
    """Print one first/final/min/max block."""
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
    """Print the MaxVIO block, then losses/compute/resources."""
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

    # MaxVIO first so it stays separate from losses and resources.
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


# Convenience alias
plot_comparison = plot_training_comparison
