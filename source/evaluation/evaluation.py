import math
import os
import subprocess
import threading
import time
import warnings

import numpy as np
import pandas as pd
import psutil
import torch
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode
from transformers import DataCollatorForLanguageModeling

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*seen_tokens.*")


def _resolve_device_index(device):
    if not torch.cuda.is_available():
        return None
    try:
        dev = device if isinstance(device, torch.device) else torch.device(device)
    except Exception:
        return None
    if dev.type != "cuda":
        return None
    return int(dev.index) if dev.index is not None else int(torch.cuda.current_device())


class _GpuDeviceSampler:
    """Sample utilisation and used memory for the active CUDA device only."""

    def __init__(self, device="cuda"):
        self.device = device
        self.device_index = _resolve_device_index(device)
        self._nvml = None
        self._handle = None
        self._mode = "none"
        self._lock = threading.RLock()
        self._init_backend()

    def _init_backend(self):
        if self.device_index is None:
            self._mode = "none"
            return
        try:
            import pynvml as nvml
            nvml.nvmlInit()
            handle = None
            try:
                uuid = torch.cuda.get_device_properties(self.device_index).uuid
                text = str(uuid or "").strip()
                if text.lower().startswith("uuid:"):
                    text = text.split(":", 1)[1].strip()
                candidates = []
                if text:
                    candidates.append(text)
                    candidates.append(text[4:] if text.startswith("GPU-") else "GPU-" + text)
                for candidate in dict.fromkeys(candidates):
                    try:
                        handle = nvml.nvmlDeviceGetHandleByUUID(candidate)
                        break
                    except Exception:
                        handle = None
            except Exception:
                handle = None
            if handle is None:
                handle = nvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml = nvml
            self._handle = handle
            self._mode = "nvml"
        except Exception:
            self._mode = "torch"

    def _sample_torch_fallback(self):
        if self.device_index is None:
            return 0.0, 0.0
        mem_gb = 0.0
        util = 0.0
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device_index)
            mem_gb = max(0.0, (float(total_bytes) - float(free_bytes))) / (1024.0 ** 3)
        except Exception:
            pass
        try:
            util_fn = getattr(torch.cuda, "utilization", None)
            if util_fn is not None:
                util = float(util_fn(self.device_index))
        except Exception:
            pass
        return util, mem_gb

    def sample(self):
        if self.device_index is None:
            return 0.0, 0.0
        with self._lock:
            if self._mode == "nvml":
                try:
                    util = float(self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
                    mem = float(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used) / (1024.0 ** 3)
                    return util, mem
                except Exception:
                    self._mode = "torch"
            if self._mode == "torch":
                return self._sample_torch_fallback()
            return 0.0, 0.0


def _process_tree_memory_gb():
    """PSS of the current Python process tree (fallback USS/RSS)."""
    try:
        root = psutil.Process(os.getpid())
    except Exception:
        return 0.0

    def _read(proc):
        try:
            info = proc.memory_full_info()
            if hasattr(info, "pss"):
                return int(info.pss)
            if hasattr(info, "uss"):
                return int(info.uss)
            return int(info.rss)
        except Exception:
            try:
                return int(proc.memory_info().rss)
            except Exception:
                return 0

    total_bytes = _read(root)
    try:
        children = root.children(recursive=True)
    except Exception:
        children = []
    for child in children:
        total_bytes += _read(child)
    return total_bytes / (1024.0 ** 3)


_DEFAULT_GPU_SAMPLERS = {}


def _get_gpu_sampler(device="cuda", gpu_sampler=None):
    if gpu_sampler is not None:
        return gpu_sampler
    key = str(device)
    if key not in _DEFAULT_GPU_SAMPLERS:
        _DEFAULT_GPU_SAMPLERS[key] = _GpuDeviceSampler(device)
    return _DEFAULT_GPU_SAMPLERS[key]


def take_resource_snapshot(resources, device="cuda", gpu_sampler=None):
    """Append process-tree CPU / active-device GPU / PSS memory for one batch."""
    cpu_pct = psutil.cpu_percent(interval=None)
    sys_mem = _process_tree_memory_gb()
    sampler = _get_gpu_sampler(device=device, gpu_sampler=gpu_sampler)
    gpu_util, gpu_mem = sampler.sample()
    resources.append({
        "cpu": float(cpu_pct),
        "gpu": float(gpu_util),
        "gmem": float(gpu_mem),
        "smem": float(sys_mem),
    })


def _process_rss_gb():
    return _process_tree_memory_gb()


def _count_target_utf8_bytes(tokenizer, shift_labels):
    if tokenizer is None:
        return 0

    total_bytes = 0
    for ids in shift_labels.detach().cpu().tolist():
        ids = [int(token) for token in ids if int(token) != -100]
        if not ids:
            continue
        text = tokenizer.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        total_bytes += len(text.encode("utf-8"))
    return total_bytes


def _estimate_activated_params(config, total_params, avg_activated, num_moe_layers):
    n_routed = (
        getattr(config, "n_routed_experts", None)
        or getattr(config, "num_experts", None)
    )
    moe_inter = getattr(config, "moe_intermediate_size", None)
    hidden = getattr(config, "hidden_size", None) or getattr(config, "n_embd", None)

    if not (n_routed and moe_inter and hidden and total_params):
        return None

    layers = int(num_moe_layers) if num_moe_layers else (
        getattr(config, "num_hidden_layers", None)
        or getattr(config, "n_layer", 0)
    )
    if not layers:
        return None

    expert_params = 3 * int(moe_inter) * int(hidden)
    inactive = max(0.0, float(n_routed) - float(avg_activated))
    inactive *= expert_params * int(layers)
    return max(0, int(total_params - inactive))


def _paper_flops(config, activated_params, seq_len):
    n_layers = (
        getattr(config, "num_hidden_layers", None)
        or getattr(config, "n_layer", 0)
    )
    hidden = getattr(config, "hidden_size", None) or getattr(config, "n_embd", 0)
    vocab = getattr(config, "vocab_size", 0) or 0

    attention = 4 * int(n_layers) * int(hidden) * int(seq_len)
    lm_head = 2 * int(vocab) * int(hidden)
    per_token = 6.0 * float(activated_params) + attention + lm_head
    return per_token * int(seq_len)


def _run_generation_benchmark(
    model,
    tokenizer,
    dataset,
    device,
    num_samples=64,
    prefix_len=128,
    max_new_tokens=128,
    batch_size=8,
    min_new_tokens=1,
    repetition_penalty=1.0,
    temperature=0.0,
    num_beams=1,
    do_sample=False,
    warmup_batches=1,
):
    zero = {
        "gen_samples": 0, "gen_prefix_len": int(prefix_len),
        "gen_new_tokens": int(max_new_tokens), "gen_generated_tokens": 0,
        "gen_time_s": 0.0, "decode_tps": 0.0, "latency_ms_per_token": 0.0,
        "peak_gpu_mem_gb": 0.0, "peak_sys_mem_gb": 0.0,
    }
    if dataset is None or len(dataset) == 0:
        return zero

    n = min(int(num_samples), len(dataset))
    prefix_len = max(1, int(prefix_len))
    max_new_tokens = max(1, int(max_new_tokens))
    min_new_tokens = max(0, min(int(min_new_tokens), max_new_tokens))
    batch_size = max(1, int(batch_size))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = pad_id
    if pad_id is None:
        raise ValueError("Generation benchmark requires a pad token id.")

    def _collate_prefix(batch):
        sequences = []
        for example in batch:
            ids = torch.tensor(
                example["input_ids"][:prefix_len], dtype=torch.long
            )
            if ids.numel() == 0:
                ids = torch.tensor([pad_id], dtype=torch.long)
            sequences.append(ids)

        input_ids = torch.full(
            (len(sequences), prefix_len), pad_id, dtype=torch.long
        )
        attention_mask = torch.zeros_like(input_ids)
        for row, ids in enumerate(sequences):
            input_ids[row, -ids.numel():] = ids
            attention_mask[row, -ids.numel():] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    loader = DataLoader(
        dataset.select(range(n)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_prefix,
    )

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "do_sample": bool(do_sample),
        "num_beams": int(num_beams),
        "use_cache": True,
        "pad_token_id": pad_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
    if float(repetition_penalty) != 1.0:
        gen_kwargs["repetition_penalty"] = float(repetition_penalty)
    if tokenizer.eos_token_id is not None:
        gen_kwargs["eos_token_id"] = tokenizer.eos_token_id

    model.config.use_cache = True
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = True
        if model.generation_config.pad_token_id is None:
            model.generation_config.pad_token_id = pad_id
        if (model.generation_config.eos_token_id is None
                and tokenizer.eos_token_id is not None):
            model.generation_config.eos_token_id = tokenizer.eos_token_id

    model.eval()
    use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
    cuda_device = torch.device(device) if use_cuda else None
    gpu_sampler = _get_gpu_sampler(device=device)

    psutil.cpu_percent(interval=None)

    warmup_n = max(0, min(int(warmup_batches), len(loader)))
    if warmup_n:
        warmup_iter = iter(loader)
        for _ in range(warmup_n):
            batch = next(warmup_iter)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.no_grad():
                model.generate(**batch, **gen_kwargs)
        if use_cuda:
            torch.cuda.synchronize(cuda_device)

    peak_sys_mem_gb = _process_tree_memory_gb()
    peak_gpu_mem_gb = 0.0
    _, gpu_mem = gpu_sampler.sample()
    peak_gpu_mem_gb = max(peak_gpu_mem_gb, float(gpu_mem))

    if use_cuda:
        torch.cuda.synchronize(cuda_device)
        torch.cuda.reset_peak_memory_stats(cuda_device)

    total_new_tokens = 0
    gen_start = time.perf_counter()

    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        prompt_len = batch["input_ids"].shape[1]
        with torch.no_grad():
            generated = model.generate(**batch, **gen_kwargs)
        total_new_tokens += (
            (generated.shape[1] - prompt_len) * generated.shape[0]
        )
        peak_sys_mem_gb = max(peak_sys_mem_gb, _process_tree_memory_gb())
        _, gpu_mem = gpu_sampler.sample()
        peak_gpu_mem_gb = max(peak_gpu_mem_gb, float(gpu_mem))
        del generated

    if use_cuda:
        torch.cuda.synchronize(cuda_device)
    gen_time = time.perf_counter() - gen_start

    if use_cuda:
        torch_peak = torch.cuda.max_memory_allocated(cuda_device) / (1024 ** 3)
        peak_gpu_mem_gb = max(peak_gpu_mem_gb, float(torch_peak))
    peak_sys_mem_gb = max(peak_sys_mem_gb, _process_tree_memory_gb())

    decode_tps = total_new_tokens / gen_time if gen_time > 0 else 0.0
    latency_ms_per_token = (
        gen_time * 1000.0 / total_new_tokens if total_new_tokens > 0 else 0.0
    )

    print(
        f"\nGeneration benchmark (supplementary, not in the paper): "
        f"{n} prompts x {prefix_len} prefix tokens, {max_new_tokens} new tokens"
    )
    print(
        f"  Decode TPS: {decode_tps:.1f} tokens/s | "
        f"Latency: {latency_ms_per_token:.3f} ms/token"
    )
    print(
        f"  Peak GPU Memory: {peak_gpu_mem_gb:.2f} GB | "
        f"Peak System Memory: {peak_sys_mem_gb:.2f} GB"
    )

    return {
        "gen_samples": n, "gen_prefix_len": prefix_len,
        "gen_new_tokens": max_new_tokens,
        "gen_generated_tokens": total_new_tokens,
        "gen_time_s": gen_time, "decode_tps": decode_tps,
        "latency_ms_per_token": latency_ms_per_token,
        "peak_gpu_mem_gb": peak_gpu_mem_gb,
        "peak_sys_mem_gb": peak_sys_mem_gb,
    }


def evaluate_model(model, tokenizer, dataset, device, **kwargs):
    max_seq_len = max(2, int(kwargs.get("max_seq_len", 384)))
    eval_batch_size = int(kwargs.get("eval_batch_size", 8))
    report_bpb = bool(kwargs.get("report_bpb", True))

    paper_flops_tokens = kwargs.get("paper_flops_tokens", (2048, 4096))
    if isinstance(paper_flops_tokens, (int, float)):
        paper_flops_tokens = (int(paper_flops_tokens),)

    enable_generation_benchmark = bool(
        kwargs.get("enable_generation_benchmark", False)
    )
    gen_benchmark_samples = int(kwargs.get("gen_benchmark_samples", 64))
    gen_prefix_len = int(kwargs.get("gen_prefix_len", 128))
    gen_max_new_tokens = int(kwargs.get("gen_max_new_tokens", 128))
    gen_min_new_tokens = int(kwargs.get("gen_min_new_tokens", 1))
    gen_warmup_batches = int(kwargs.get("gen_warmup_batches", 1))
    repetition_penalty = float(kwargs.get("repetition_penalty", 1.0))
    temperature = float(kwargs.get("temperature", 0.0))
    num_beams = int(kwargs.get("num_beams", 1))
    do_sample = bool(kwargs.get("do_sample", False))

    gen_prefix_len = max(1, min(gen_prefix_len, max_seq_len - 1))
    gen_max_new_tokens = max(
        1, min(gen_max_new_tokens, max_seq_len - gen_prefix_len)
    )
    gen_min_new_tokens = max(0, min(gen_min_new_tokens, gen_max_new_tokens))

    model.eval()
    unwrapped = model.module if hasattr(model, "module") else model
    gpu_sampler = _get_gpu_sampler(device=device)
    psutil.cpu_percent(interval=None)

    is_pure_dynmoe = (
        hasattr(unwrapped.config, "model_type")
        and unwrapped.config.model_type == "dynmoe"
    )
    is_routing_prototype = False
    if not is_pure_dynmoe:
        for module in unwrapped.modules():
            if hasattr(module, "update_biases") or hasattr(module, "thresholds"):
                is_routing_prototype = True
                break

    n_experts = (
        getattr(unwrapped.config, "n_routed_experts", None)
        or getattr(unwrapped.config, "num_experts", 8)
    )

    class ExpertHook:
        def __init__(self, n_exp):
            self.global_counts = np.zeros(n_exp, dtype=np.float64)
            self.batch_vios = []
            self.batch_counts = None
            self.is_pure_dynmoe = is_pure_dynmoe
            self.is_routing = is_routing_prototype

        def __call__(self, module, inp, out):
            if self.is_pure_dynmoe:
                counts = (out[1] > 1e-8).float().sum(dim=0).detach().cpu().numpy()
            elif self.is_routing:
                counts = (out[0] > 1e-8).float().sum(dim=0).detach().cpu().numpy()
            else:
                topk_idx = out[0]
                if topk_idx.is_floating_point():
                    topk_idx = topk_idx.long()
                counts = torch.bincount(
                    topk_idx.flatten(),
                    minlength=getattr(module, "n_routed_experts", n_experts),
                ).cpu().numpy()

            if self.batch_counts is None:
                self.batch_counts = counts.copy()
            else:
                self.batch_counts += counts
            self.global_counts += counts

        def reset_batch(self):
            self.batch_counts = None

    hook_obj = ExpertHook(n_experts)
    hooks = []

    if hasattr(unwrapped, "model") and hasattr(unwrapped.model, "layers"):
        layers = unwrapped.model.layers
    elif (hasattr(unwrapped, "transformer")
          and hasattr(unwrapped.transformer, "decoder")
          and hasattr(unwrapped.transformer.decoder, "layers")):
        layers = unwrapped.transformer.decoder.layers
    elif hasattr(unwrapped, "layers"):
        layers = unwrapped.layers
    else:
        layers = None

    if layers is not None:
        for layer in layers:
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
                hooks.append(layer.mlp.gate.register_forward_hook(hook_obj))
    else:
        for module in unwrapped.modules():
            if hasattr(module, "n_routed_experts") and (
                hasattr(module, "gate_proj") or hasattr(module, "thresholds")
            ):
                hooks.append(module.register_forward_hook(hook_obj))

    num_moe_layers = len(hooks)
    print(f"Attached {num_moe_layers} expert-balance hooks")

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False, pad_to_multiple_of=8
    )
    loader = DataLoader(
        dataset, batch_size=eval_batch_size, collate_fn=data_collator,
        shuffle=False, num_workers=0, pin_memory=True,
    )
    num_batches = len(loader)

    flop_batch = next(iter(loader), None)
    measured_flops = 0
    if flop_batch is not None:
        flop_batch = {key: value.to(device) for key, value in flop_batch.items()
                      if torch.is_tensor(value)}
        flop_counter = FlopCounterMode(display=False)
        with flop_counter, torch.no_grad():
            model(**flop_batch)
        measured_flops = flop_counter.get_total_flops()
        del flop_batch
        hook_obj.global_counts = np.zeros(n_experts, dtype=np.float64)
        hook_obj.batch_vios = []
        hook_obj.reset_batch()

    total_loss = 0.0
    total_tokens = 0
    total_bytes = 0
    resources = []
    eval_start = time.time()

    with torch.no_grad():
        for batch in loader:
            hook_obj.reset_batch()
            batch = {key: value.to(device) for key, value in batch.items()
                     if torch.is_tensor(value)}
            logits = model(**batch).logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = batch["labels"][..., 1:].contiguous()

            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
                ignore_index=-100,
            )
            total_loss += loss.float().sum().item()
            total_tokens += (shift_labels != -100).sum().item()

            if report_bpb:
                total_bytes += _count_target_utf8_bytes(tokenizer, shift_labels)

            if hook_obj.batch_counts is not None:
                total = hook_obj.batch_counts.sum()
                if total > 0:
                    expected = total / len(hook_obj.batch_counts)
                    hook_obj.batch_vios.append(
                        np.max(np.abs(hook_obj.batch_counts - expected)) / total
                    )
            take_resource_snapshot(resources, device=device, gpu_sampler=gpu_sampler)

    forward_time = time.time() - eval_start

    avg_loss = total_loss / total_tokens if total_tokens else float("inf")
    perplexity = math.exp(avg_loss) if total_tokens else float("inf")
    bpb = (
        (total_loss / total_bytes) / math.log(2.0)
        if report_bpb and total_bytes > 0 else None
    )

    total_counts = hook_obj.global_counts.sum()
    if total_counts > 0:
        expected = total_counts / len(hook_obj.global_counts)
        global_vio = np.max(np.abs(hook_obj.global_counts - expected)) / total_counts
    else:
        global_vio = 0.0

    batch_vios = hook_obj.batch_vios
    avg_batch_vio = float(np.mean(batch_vios)) if batch_vios else 0.0
    min_batch_vio = float(np.min(batch_vios)) if batch_vios else 0.0
    max_batch_vio = float(np.max(batch_vios)) if batch_vios else 0.0
    avg_flops = measured_flops / 1e9 if measured_flops else 0.0
    inference_gflops = (
        measured_flops * num_batches / forward_time / 1e9
        if measured_flops and forward_time > 0 else 0.0
    )

    if is_pure_dynmoe or is_routing_prototype:
        avg_activated = (
            hook_obj.global_counts.sum() / (total_tokens * num_moe_layers)
            if total_tokens > 0 and num_moe_layers > 0 else 0.0
        )
    else:
        avg_activated = getattr(unwrapped.config, "num_experts_per_tok", 2) or 2
    if not avg_activated:
        avg_activated = getattr(unwrapped.config, "num_experts_per_tok", 2) or 2

    total_params = sum(parameter.numel() for parameter in unwrapped.parameters())
    activated_params = _estimate_activated_params(
        unwrapped.config, total_params, avg_activated, num_moe_layers
    )
    if not activated_params:
        has_moe_config = hasattr(unwrapped.config, "n_routed_experts")
        if not (is_pure_dynmoe or is_routing_prototype or has_moe_config):
            activated_params = total_params
        else:
            n_shared = getattr(unwrapped.config, "n_shared_experts", 2) or 2
            moe_inter = getattr(unwrapped.config, "moe_intermediate_size", 1408)
            hidden_size = getattr(unwrapped.config, "hidden_size", 2048)
            expert_params = 3 * moe_inter * hidden_size
            activated_params = (
                (n_shared + avg_activated) * expert_params * (num_moe_layers or 1)
            )
    activated_params = int(activated_params)
    active_param_ratio = (
        100.0 * activated_params / total_params if total_params else 0.0
    )

    paper_flops = {
        int(seq_len): _paper_flops(unwrapped.config, activated_params, int(seq_len))
        for seq_len in paper_flops_tokens
    }

    for hook in hooks:
        hook.remove()

    gen_metrics = None
    if enable_generation_benchmark:
        try:
            gen_metrics = _run_generation_benchmark(
                model=unwrapped, tokenizer=tokenizer, dataset=dataset,
                device=device, num_samples=gen_benchmark_samples,
                prefix_len=gen_prefix_len, max_new_tokens=gen_max_new_tokens,
                batch_size=eval_batch_size, min_new_tokens=gen_min_new_tokens,
                repetition_penalty=repetition_penalty, temperature=temperature,
                num_beams=num_beams, do_sample=do_sample,
                warmup_batches=gen_warmup_batches,
            )
        except Exception as exc:
            print(f"[evaluate_model] Generation benchmark failed: {exc}")

    avg_tps = total_tokens / forward_time if forward_time > 0 else 0.0
    avg_cpu = float(np.mean([row["cpu"] for row in resources])) if resources else 0.0
    avg_gpu = float(np.mean([row["gpu"] for row in resources])) if resources else 0.0
    avg_smem = float(np.mean([row["smem"] for row in resources])) if resources else 0.0
    avg_gmem = float(np.mean([row["gmem"] for row in resources])) if resources else 0.0

    results = {
        "Dataset":                              "MiniPile",
        "Average TPS (inference)":              f"{avg_tps:.1f}",
        "Average CPU Usage (%)":                f"{avg_cpu:.1f}",
        "Average GPU Usage (%)":                f"{avg_gpu:.1f}",
        "Average System Memory (GB)":           f"{avg_smem:.2f}",
        "Average GPU Memory (GB)":              f"{avg_gmem:.2f}",
        "FLOPs per Batch (GFLOP)":              f"{avg_flops:.1f}",
        "Inference GFLOP/s":                    f"{inference_gflops:.1f}",
        "Global MaxVIO":                        f"{global_vio:.4f}",
        "Average Batch MaxVIO":                 f"{avg_batch_vio:.4f}",
        "Min Batch MaxVIO":                     f"{min_batch_vio:.4f}",
        "Max Batch MaxVIO":                     f"{max_batch_vio:.4f}",
        "Avg Activated Experts":                f"{avg_activated:.2f}",
        "Total Parameters":                     f"{total_params:,}",
        "Total Active Parameters (inference)":  f"{activated_params:,}",
        "Active Parameter Ratio (%)":           f"{active_param_ratio:.2f}",
        "Loss (cross-entropy)":                 f"{avg_loss:.4f}",
        "Perplexity":                           f"{perplexity:.2f}",
        "Bits per Byte (BPB)":                  f"{bpb:.4f}" if bpb is not None else "N/A",
    }

    for seq_len, flops in paper_flops.items():
        tag = f"{seq_len // 1024}K" if seq_len % 1024 == 0 else str(seq_len)
        results[f"FLOPs per {tag} Tokens (T)"] = f"{flops / 1e12:.2f}"

    if gen_metrics is not None:
        results.update({
            "Autoregressive Decode TPS (tokens/sec)": f"{gen_metrics['decode_tps']:.1f}",
            "Autoregressive Latency (ms/token)":      f"{gen_metrics['latency_ms_per_token']:.3f}",
            "Peak GPU Memory (GB)":                   f"{gen_metrics['peak_gpu_mem_gb']:.2f}",
            "Peak System Memory (GB)":                f"{gen_metrics['peak_sys_mem_gb']:.2f}",
        })

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS - MINIPILE")
    print("=" * 70)
    print(pd.DataFrame(list(results.items()), columns=["Metric", "Value"]).to_string(index=False))
    print("=" * 70)

    return results