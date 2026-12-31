"""MiniPile evaluation with fixed memory, routing and generation accounting.

Fixes relative to the original evaluation:
* no ``CUDA_VISIBLE_DEVICES`` override; dtype follows the A100-BF16 / T4-FP16
  rule and is reported;
* the backbone is called without ``labels`` and shifted cross-entropy is
  computed in chunks, so no ``[B, L, V]`` logits tensor or ``.contiguous()``
  copy is materialised;
* ``max_seq_len`` is applied to every evaluation batch through the original
  DeepSeekMoE tokenizer (with distinct pad token) and standard
  ``DataCollatorForLanguageModeling``;
* padding masks come from ``attention_mask == 0``;
* routing counts use the strict ``GateOutput`` contract (never ``probs > 1e-8``)
  and are accumulated on the GPU per surviving layer ``E_l``;
* MaxVio uses the single unified definition from :mod:`routing_metrics`;
* active parameters use the shared exact per-layer formula from
  :mod:`routing_metrics`;
* FLOPs are analytical (no ``FlopCounterMode`` on custom grouped GEMMs);
* CPU memory is process-tree PSS; GPU memory is per-rank CUDA allocator
  statistics; resource snapshots and BPB decoding happen outside the timer;
* generation separates prefill from decode and labels end-to-end TPS
  accurately;
* cached JSON results carry a code+checkpoint fingerprint
  (:mod:`evaluation.cache_utils`).
"""
from __future__ import annotations

import math
import os
import threading
import time
import warnings

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import DataCollatorForLanguageModeling
from transformers.cache_utils import DynamicCache

from ..data_preprocessing.preprocessing import ensure_distinct_pad_token
from ..memory_utils import process_tree_pss_gb as _process_tree_pss_gb
from .routing_metrics import (
    active_parameter_summary,
    analytical_forward_flops,
    counts_from_gate_output,
    format_float_list,
    format_int_list,
    get_moe_layers,
    layer_n_experts,
    max_vio_from_counts,
    max_vio_tensor,
    mean_max_vio,
    paper_flops_per_sequence,
    per_layer_max_vio,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*seen_tokens.*")


# ---------------------------------------------------------------------------
# Resource sampling (PSS + active-rank CUDA memory)
# ---------------------------------------------------------------------------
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


class _ActiveGpuUtilSampler:
    """Sample GPU utilisation for the active CUDA rank (NVML preferred)."""

    def __init__(self, device="cuda"):
        self.device_index = _resolve_device_index(device)
        self._nvml = None
        self._handle = None
        self._lock = threading.RLock()
        self._init_backend()

    def _init_backend(self):
        if self.device_index is None:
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
        except Exception:
            self._nvml = None
            self._handle = None

    def sample_util(self):
        if self.device_index is None:
            return 0.0
        with self._lock:
            if self._nvml is not None and self._handle is not None:
                try:
                    return float(self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
                except Exception:
                    pass
            try:
                util_fn = getattr(torch.cuda, "utilization", None)
                if util_fn is not None:
                    return float(util_fn(self.device_index))
            except Exception:
                pass
            return 0.0


def _cuda_allocated_gb(device_index):
    if device_index is None:
        return 0.0
    try:
        return float(torch.cuda.memory_allocated(device_index)) / (1024.0 ** 3)
    except Exception:
        return 0.0


_GPU_SAMPLERS = {}


def _get_gpu_sampler(device="cuda"):
    key = str(device)
    if key not in _GPU_SAMPLERS:
        _GPU_SAMPLERS[key] = _ActiveGpuUtilSampler(device)
    return _GPU_SAMPLERS[key]


def take_resource_snapshot(resources, device="cuda", gpu_sampler=None):
    """Append CPU%, active-rank CUDA memory, GPU util and process-tree PSS."""
    cpu_pct = psutil.cpu_percent(interval=None)
    sys_mem = _process_tree_pss_gb()
    sampler = gpu_sampler if gpu_sampler is not None else _get_gpu_sampler(device)
    gpu_util = sampler.sample_util()
    gpu_mem = _cuda_allocated_gb(sampler.device_index)
    resources.append(
        {
            "cpu": float(cpu_pct),
            "gpu": float(gpu_util),
            "gmem": float(gpu_mem),
            "smem": float(sys_mem),
        }
    )


def _count_targets_utf8_bytes(tokenizer, target_rows):
    """UTF-8 bytes covered by predicted tokens; run outside the timed loop."""
    if tokenizer is None or not target_rows:
        return 0
    total_bytes = 0
    for row in target_rows:
        ids = [int(token) for token in row if int(token) != -100]
        if not ids:
            continue
        text = tokenizer.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        total_bytes += len(text.encode("utf-8"))
    return total_bytes


# ---------------------------------------------------------------------------
# Chunked shifted cross-entropy (no full-vocabulary logits)
# ---------------------------------------------------------------------------
def _chunked_shifted_loss(lm_head, hidden, labels, chunk_size=256):
    """Return ``(loss_sum, token_count)`` tensors without B*L*V logits."""
    device = hidden.device
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_tokens = torch.zeros((), dtype=torch.float64, device=device)
    loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=-100)
    seq_len = labels.shape[1]
    if seq_len < 2:
        return total_loss, total_tokens
    for row in range(labels.shape[0]):
        row_hidden = hidden[row]
        row_labels = labels[row]
        for start in range(0, seq_len - 1, int(chunk_size)):
            end = min(start + int(chunk_size), seq_len - 1)
            if end <= start:
                break
            logits = lm_head(row_hidden[start:end]).float()
            targets = row_labels[start + 1 : end + 1]
            total_loss = total_loss + loss_fct(logits, targets).to(torch.float64)
            total_tokens = total_tokens + (targets != -100).sum().to(torch.float64)
    return total_loss, total_tokens


# ---------------------------------------------------------------------------
# Generation benchmark (prefill / decode split)
# ---------------------------------------------------------------------------
def _sample_next_token(logits, do_sample=False, temperature=0.0):
    if do_sample:
        temp = max(float(temperature), 1e-5)
        probs = torch.softmax(logits.float() / temp, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
    return logits.argmax(dim=-1)


def _prefill_and_generate_greedy(
    model, batch, device, max_new_tokens, min_new_tokens, do_sample, temperature
):
    """Manual left-padded greedy/sampling loop with an explicit KV cache.

    Returns ``(total_new_tokens, prefill_tokens, prefill_time, decode_time)``.
    """
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    bsz = input_ids.shape[0]
    use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")

    def _sync():
        if use_cuda:
            torch.cuda.synchronize(torch.device(device))

    backbone = model.model if hasattr(model, "model") else model
    lm_head = model.lm_head if hasattr(model, "lm_head") else None

    def _last_logits(ids, mask, position_ids, cache):
        out = backbone(
            input_ids=ids,
            attention_mask=mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        hidden = out.last_hidden_state
        hidden = hidden[:, -1:, :] if hidden.dim() == 3 else hidden
        if lm_head is not None:
            return lm_head(hidden).float()[:, -1, :]
        return out.logits[:, -1, :].float()

    # Prefill: correct positions for left padding come from attention_mask.
    _sync()
    prefill_start = time.perf_counter()
    cache = DynamicCache()
    pos = attention_mask.long().cumsum(-1) - 1
    pos.masked_fill_(attention_mask == 0, 1)
    logits = _last_logits(input_ids, attention_mask, pos, cache)
    next_token = _sample_next_token(logits, do_sample, temperature)
    _sync()
    prefill_time = time.perf_counter() - prefill_start

    prefill_tokens = int(attention_mask.sum().item())
    total_new_tokens = bsz

    # Fixed-length decode benchmark: no EOS check or .item() host sync inside
    # the timed decode loop.  This measures decode throughput cleanly.
    decode_start = time.perf_counter()
    cur_mask = attention_mask
    for _ in range(1, max_new_tokens):
        cur_mask = torch.cat(
            [cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=device)], dim=1
        )
        pos = cur_mask.long().cumsum(-1) - 1
        pos.masked_fill_(cur_mask == 0, 1)
        pos = pos[:, -1:]
        logits = _last_logits(next_token[:, None], cur_mask, pos, cache)
        next_token = _sample_next_token(logits, do_sample, temperature)
        total_new_tokens += bsz
    _sync()
    decode_time = time.perf_counter() - decode_start
    return total_new_tokens, prefill_tokens, prefill_time, decode_time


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
    """Optional generation micro-benchmark with separate prefill/decode timing."""
    zero = {
        "gen_samples": 0, "gen_prefix_len": int(prefix_len),
        "gen_new_tokens": int(max_new_tokens), "gen_generated_tokens": 0,
        "gen_time_s": 0.0, "prefill_time_s": 0.0, "decode_time_s": 0.0,
        "prefill_tps": 0.0, "decode_tps": 0.0, "end_to_end_tps": 0.0,
        "latency_ms_per_token": 0.0,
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
            ids = torch.tensor(example["input_ids"][:prefix_len], dtype=torch.long)
            if ids.numel() == 0:
                ids = torch.tensor([pad_id], dtype=torch.long)
            sequences.append(ids)
        input_ids = torch.full((len(sequences), prefix_len), pad_id, dtype=torch.long)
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

    model.eval()
    model.config.use_cache = True
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = True
        if model.generation_config.pad_token_id is None:
            model.generation_config.pad_token_id = pad_id
        if (model.generation_config.eos_token_id is None
                and tokenizer.eos_token_id is not None):
            model.generation_config.eos_token_id = tokenizer.eos_token_id

    use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
    cuda_device = torch.device(device) if use_cuda else None
    device_index = _resolve_device_index(device)
    gpu_sampler = _get_gpu_sampler(device)
    psutil.cpu_percent(interval=None)

    # Warm-up.
    warmup_n = max(0, min(int(warmup_batches), len(loader)))
    if warmup_n:
        warmup_iter = iter(loader)
        for _ in range(warmup_n):
            batch = next(warmup_iter)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.no_grad():
                _prefill_and_generate_greedy(
                    model, batch, device,
                    max_new_tokens=min(2, max_new_tokens),
                    min_new_tokens=min(min_new_tokens, min(2, max_new_tokens)),
                    do_sample=False, temperature=0.0,
                )
        if use_cuda:
            torch.cuda.synchronize(cuda_device)

    peak_sys_mem_gb = _process_tree_pss_gb()
    if use_cuda:
        torch.cuda.synchronize(cuda_device)
        torch.cuda.reset_peak_memory_stats(cuda_device)

    manual_split = (
        int(num_beams) == 1 and float(repetition_penalty) == 1.0
    )
    total_new_tokens = 0
    prefill_tokens = 0
    prefill_generated_tokens = 0
    prefill_time = 0.0
    decode_time = 0.0
    gen_start = time.perf_counter()

    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            if manual_split:
                toks, pref_toks, pref_t, dec_t = _prefill_and_generate_greedy(
                    model, batch, device,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=min_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature,
                )
                total_new_tokens += toks
                prefill_generated_tokens += int(batch["input_ids"].shape[0])
                prefill_tokens += pref_toks
                prefill_time += pref_t
                decode_time += dec_t
            else:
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
                prompt_len = batch["input_ids"].shape[1]
                generated = model.generate(**batch, **gen_kwargs)
                new_toks = int((generated.shape[1] - prompt_len) * generated.shape[0])
                total_new_tokens += new_toks
                prefill_tokens += int(batch["attention_mask"].sum().item())
                del generated
        # Resource sampling is deliberately outside the timed region.
        peak_sys_mem_gb = max(peak_sys_mem_gb, _process_tree_pss_gb())
        del batch

    if use_cuda:
        torch.cuda.synchronize(cuda_device)
    end_to_end_time = time.perf_counter() - gen_start
    if not manual_split:
        # No split available for beam search / repetition penalty.
        decode_time = end_to_end_time
    peak_sys_mem_gb = max(peak_sys_mem_gb, _process_tree_pss_gb())

    peak_gpu_mem_gb = 0.0
    if use_cuda:
        peak_gpu_mem_gb = torch.cuda.max_memory_allocated(cuda_device) / (1024 ** 3)
    peak_gpu_mem_gb = max(peak_gpu_mem_gb, _cuda_allocated_gb(device_index))

    total_time = prefill_time + decode_time if manual_split else end_to_end_time
    decode_new_tokens = (
        max(0, total_new_tokens - prefill_generated_tokens) if manual_split else 0
    )
    end_to_end_tps = total_new_tokens / total_time if total_time > 0 else 0.0
    prefill_tps = prefill_tokens / prefill_time if prefill_time > 0 else 0.0
    decode_tps = decode_new_tokens / decode_time if decode_time > 0 else 0.0
    if manual_split and decode_new_tokens > 0:
        latency_ms_per_token = decode_time * 1000.0 / decode_new_tokens
    else:
        latency_ms_per_token = (
            total_time * 1000.0 / total_new_tokens if total_new_tokens > 0 else 0.0
        )

    print(
        f"\nGeneration benchmark (supplementary, not in the paper): "
        f"{n} prompts x {prefix_len} prefix tokens, {max_new_tokens} new tokens"
    )
    print(
        f"  End-to-End TPS: {end_to_end_tps:.1f} tokens/s | "
        f"Prefill TPS: {prefill_tps:.1f} tokens/s | "
        f"Decode TPS: {decode_tps:.1f} tokens/s"
    )
    print(
        f"  Prefill time: {prefill_time * 1000.0:.1f} ms | "
        f"Decode time: {decode_time * 1000.0:.1f} ms | "
        f"Decode latency: {latency_ms_per_token:.3f} ms/token"
    )
    print(
        f"  Peak GPU Memory: {peak_gpu_mem_gb:.2f} GB | "
        f"Peak System Memory (PSS): {peak_sys_mem_gb:.2f} GB"
    )

    return {
        "gen_samples": n,
        "gen_prefix_len": prefix_len,
        "gen_new_tokens": max_new_tokens,
        "gen_generated_tokens": total_new_tokens,
        "gen_time_s": total_time,
        "prefill_time_s": prefill_time,
        "decode_time_s": decode_time,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "end_to_end_tps": end_to_end_tps,
        "latency_ms_per_token": latency_ms_per_token,
        "peak_gpu_mem_gb": peak_gpu_mem_gb,
        "peak_sys_mem_gb": peak_sys_mem_gb,
    }


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------
def evaluate_model(model, tokenizer, dataset, device, **kwargs):
    """Evaluate one model on the tokenised MiniPile test split."""
    max_seq_len = max(2, int(kwargs.get("max_seq_len", 512)))
    eval_batch_size = max(1, int(kwargs.get("eval_batch_size", 8)))
    report_bpb = bool(kwargs.get("report_bpb", True))

    paper_flops_tokens = kwargs.get("paper_flops_tokens", (2048, 4096))
    if isinstance(paper_flops_tokens, (int, float)):
        paper_flops_tokens = (int(paper_flops_tokens),)

    enable_generation_benchmark = bool(kwargs.get("enable_generation_benchmark", False))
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
    gen_max_new_tokens = max(1, min(gen_max_new_tokens, max_seq_len - gen_prefix_len))
    gen_min_new_tokens = max(0, min(gen_min_new_tokens, gen_max_new_tokens))

    if tokenizer is not None:
        changed_pad = ensure_distinct_pad_token(tokenizer)
        emb = model.get_input_embeddings()
        if changed_pad and emb is not None and len(tokenizer) > emb.weight.shape[0]:
            model.resize_token_embeddings(len(tokenizer))
    model.eval()
    unwrapped = model.module if hasattr(model, "module") else model
    use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
    cuda_device = torch.device(device) if use_cuda else None
    gpu_sampler = _get_gpu_sampler(device)
    psutil.cpu_percent(interval=None)

    moe_layers = get_moe_layers(unwrapped)
    layer_e = [int(layer_n_experts(layer)) for layer in moe_layers]
    num_moe_layers = len(moe_layers)
    print(f"Attached {num_moe_layers} routing hooks (per-layer E_l={layer_e})")

    device_t = torch.device(device)
    global_counts = [
        torch.zeros(e_l, dtype=torch.float64, device=device_t) for e_l in layer_e
    ]
    batch_counts = [
        torch.zeros(e_l, dtype=torch.float64, device=device_t) for e_l in layer_e
    ]
    batch_vios = []

    current_valid_mask = {"mask": None}

    def make_hook(layer_idx, e_l):
        def _hook(module, inputs, output):
            counts, _valid = counts_from_gate_output(
                output, e_l, valid_token_mask=current_valid_mask["mask"]
            )
            counts = counts.detach().to(device=device_t, dtype=torch.float64)
            if counts.numel() != e_l:
                return
            global_counts[layer_idx].add_(counts)
            batch_counts[layer_idx].add_(counts)
        return _hook

    hooks = []
    for layer_idx, layer in enumerate(moe_layers):
        gate = layer.mlp.gate if hasattr(layer, "mlp") else layer.gate
        hooks.append(gate.register_forward_hook(make_hook(layer_idx, layer_e[layer_idx])))

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False, pad_to_multiple_of=8
    )
    loader = DataLoader(
        dataset,
        batch_size=eval_batch_size,
        collate_fn=collator,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )
    num_batches = len(loader)

    backbone = getattr(unwrapped, "model", None)
    lm_head = getattr(unwrapped, "lm_head", None)
    if backbone is None:
        backbone = unwrapped
        lm_head = None

    total_loss_t = torch.zeros((), dtype=torch.float64, device=device_t)
    total_tokens_t = torch.zeros((), dtype=torch.float64, device=device_t)
    eval_valid_tokens_t = torch.zeros((), dtype=torch.float64, device=device_t)
    target_rows_for_bpb = []
    resources = []
    forward_time = 0.0

    with torch.no_grad():
        for batch in loader:
            for counts in batch_counts:
                counts.zero_()
            batch = {
                key: value.to(device)
                for key, value in batch.items()
                if torch.is_tensor(value)
            }
            labels = batch.pop("labels", None)
            inputs = {
                key: value
                for key, value in batch.items()
                if key in ("input_ids", "attention_mask", "position_ids")
            }
            attention_mask = inputs.get("attention_mask")
            current_valid_mask["mask"] = attention_mask
            if attention_mask is not None:
                eval_valid_tokens_t = eval_valid_tokens_t + attention_mask.to(torch.float64).sum()
            elif "input_ids" in inputs:
                eval_valid_tokens_t = eval_valid_tokens_t + float(inputs["input_ids"].numel())

            # Time only the forward + chunked loss, with a sync boundary so
            # the GPU work is attributed to this batch.
            if use_cuda:
                torch.cuda.synchronize(cuda_device)
            start = time.perf_counter()
            outputs = backbone(**inputs, use_cache=False, return_dict=True)
            hidden = getattr(outputs, "last_hidden_state", None)
            if hidden is None and isinstance(outputs, (tuple, list)):
                hidden = outputs[0]
            loss_part = token_part = None
            if labels is not None and hidden is not None and lm_head is not None:
                loss_part, token_part = _chunked_shifted_loss(lm_head, hidden, labels)
            if use_cuda:
                torch.cuda.synchronize(cuda_device)
            forward_time += time.perf_counter() - start

            if loss_part is not None:
                total_loss_t = total_loss_t + loss_part.detach()
                total_tokens_t = total_tokens_t + token_part.detach()
            if report_bpb and labels is not None:
                # Store only predicted-token targets for post-loop decoding.
                target_rows_for_bpb.append(labels[:, 1:].detach().cpu())

            # Per-layer unified batch MaxVio computed on-device, with a single
            # host synchronisation per batch instead of one per layer.
            if batch_counts:
                layer_vios = torch.stack([max_vio_tensor(c) for c in batch_counts])
                layer_nonempty = torch.stack(
                    [c.detach().sum() > 0 for c in batch_counts]
                ).to(layer_vios.dtype)
                denom = layer_nonempty.sum()
                mean_vio = (layer_vios * layer_nonempty).sum() / denom.clamp_min(1.0)
                nan = torch.full_like(mean_vio, float("nan"))
                value = float(torch.where(denom > 0.0, mean_vio, nan).item())
                if math.isfinite(value):
                    batch_vios.append(value)

            del outputs, hidden, loss_part, token_part
            # Sampled outside the timed region.
            take_resource_snapshot(resources, device=device, gpu_sampler=gpu_sampler)

    for hook in hooks:
        hook.remove()

    total_loss = float(total_loss_t.item())
    total_tokens = int(total_tokens_t.item())
    eval_valid_tokens = int(eval_valid_tokens_t.item())
    if use_cuda:
        torch.cuda.synchronize(cuda_device)

    # BPB decoding happens after the timed loop.
    total_bytes = _count_targets_utf8_bytes(tokenizer, target_rows_for_bpb) if report_bpb else 0

    avg_loss = total_loss / total_tokens if total_tokens else float("inf")
    perplexity = math.exp(avg_loss) if total_tokens else float("inf")
    bpb = (
        (total_loss / total_bytes) / math.log(2.0)
        if report_bpb and total_bytes > 0 else None
    )

    global_counts_np = [counts.detach().cpu().numpy().astype(np.float64) for counts in global_counts]
    per_layer_vio = per_layer_max_vio(global_counts_np)
    global_vio = mean_max_vio(global_counts_np)
    avg_batch_vio = float(np.mean(batch_vios)) if batch_vios else 0.0
    min_batch_vio = float(np.min(batch_vios)) if batch_vios else 0.0
    max_batch_vio = float(np.max(batch_vios)) if batch_vios else 0.0

    avg_k_per_layer = [
        (float(c.sum()) / float(eval_valid_tokens)) if eval_valid_tokens > 0 else 0.0
        for c in global_counts_np
    ]
    avg_activated = float(np.mean(avg_k_per_layer)) if avg_k_per_layer else 0.0

    active_summary = active_parameter_summary(
        unwrapped,
        avg_k_per_layer=avg_k_per_layer,
        counts_per_layer=global_counts_np,
    )
    total_params = int(active_summary["total_params"])
    activated_params = int(active_summary["active_params"])
    active_param_ratio = 100.0 * activated_params / total_params if total_params else 0.0

    # Analytical FLOPs over all evaluated tokens (no custom-GEMM undercount).
    total_flops = analytical_forward_flops(
        activated_params, total_tokens, unwrapped.config, seq_len=max_seq_len
    )
    avg_flops = total_flops / max(num_batches, 1) / 1e9
    inference_gflops = total_flops / forward_time / 1e9 if forward_time > 0 else 0.0
    avg_tps = total_tokens / forward_time if forward_time > 0 else 0.0

    paper_flops = {
        int(seq_len): paper_flops_per_sequence(
            activated_params, unwrapped.config, int(seq_len)
        )
        for seq_len in paper_flops_tokens
    }

    gen_metrics = None
    if enable_generation_benchmark:
        try:
            gen_metrics = _run_generation_benchmark(
                model=unwrapped,
                tokenizer=tokenizer,
                dataset=dataset,
                device=device,
                num_samples=gen_benchmark_samples,
                prefix_len=gen_prefix_len,
                max_new_tokens=gen_max_new_tokens,
                batch_size=eval_batch_size,
                min_new_tokens=gen_min_new_tokens,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                num_beams=num_beams,
                do_sample=do_sample,
                warmup_batches=gen_warmup_batches,
            )
        except Exception as exc:
            print(f"[evaluate_model] Generation benchmark failed: {exc}")

    avg_cpu = float(np.mean([row["cpu"] for row in resources])) if resources else 0.0
    avg_gpu = float(np.mean([row["gpu"] for row in resources])) if resources else 0.0
    avg_smem = float(np.mean([row["smem"] for row in resources])) if resources else 0.0
    avg_gmem = float(np.mean([row["gmem"] for row in resources])) if resources else 0.0

    dtype_name = str(next(unwrapped.parameters()).dtype).replace("torch.", "")
    results = {
        "Dataset":                              "MiniPile",
        "Model Path":                           str(kwargs.get("model_path", "")),
        "Evaluation dtype":                     dtype_name,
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
        "Average Active k_l":                   f"{avg_activated:.2f}",
        "Per-Layer Avg Active k_l":             format_float_list(avg_k_per_layer),
        "Per-Layer E_l":                        format_int_list(layer_e),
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
        results.update(
            {
                "Autoregressive End-to-End TPS (tokens/sec)": f"{gen_metrics['end_to_end_tps']:.1f}",
                "Autoregressive Prefill TPS (tokens/sec)": f"{gen_metrics['prefill_tps']:.1f}",
                "Autoregressive Decode TPS (tokens/sec)": f"{gen_metrics['decode_tps']:.1f}",
                "Autoregressive Latency (ms/token)": f"{gen_metrics['latency_ms_per_token']:.3f}",
                "Peak GPU Memory (GB)": f"{gen_metrics['peak_gpu_mem_gb']:.2f}",
                "Peak System Memory (GB)": f"{gen_metrics['peak_sys_mem_gb']:.2f}",
            }
        )

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS - MINIPILE")
    print("=" * 70)
    print(
        pd.DataFrame(list(results.items()), columns=["Metric", "Value"]).to_string(
            index=False
        )
    )
    print("=" * 70)
    return results


__all__ = ["evaluate_model", "take_resource_snapshot"]
