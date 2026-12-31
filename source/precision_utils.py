"""Distributed, precision and rank helpers shared by training/eval code."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch


def distributed_info():
    """Return ``(initialized, rank, world_size, local_rank)``."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return True, int(dist.get_rank()), int(dist.get_world_size()), int(os.environ.get("LOCAL_RANK", 0))
    except Exception:
        pass
    return False, 0, 1, int(os.environ.get("LOCAL_RANK", 0) or 0)


def is_rank_zero() -> bool:
    return distributed_info()[1] == 0


def barrier() -> None:
    initialized, _, world, _ = distributed_info()
    if initialized and world > 1:
        import torch.distributed as dist

        dist.barrier()


def all_reduce_sum_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """All-reduce SUM without changing the input's device semantics."""
    initialized, _, world, _ = distributed_info()
    if not initialized or world <= 1:
        return tensor
    import torch.distributed as dist

    work = tensor
    backend = str(dist.get_backend()).lower()
    if "nccl" in backend and not work.is_cuda:
        work = work.cuda()
    elif "gloo" in backend and work.is_cuda:
        work = work.cpu()
    dist.all_reduce(work, op=dist.ReduceOp.SUM)
    return work.to(tensor.device)


def broadcast_tensor(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    initialized, _, world, _ = distributed_info()
    if not initialized or world <= 1:
        return tensor
    import torch.distributed as dist

    work = tensor
    backend = str(dist.get_backend()).lower()
    if "nccl" in backend and not work.is_cuda:
        work = work.cuda()
    elif "gloo" in backend and work.is_cuda:
        work = work.cpu()
    dist.broadcast(work, src=src)
    return work.to(tensor.device)


def _capability(device_index: Optional[int] = None):
    if not torch.cuda.is_available():
        return None
    try:
        if device_index is None:
            device_index = torch.cuda.current_device()
        return torch.cuda.get_device_capability(device_index)
    except Exception:
        return None


def detect_precision(device: Optional[Any] = None) -> Dict[str, Any]:
    """Select BF16 on A100/newer GPUs and FP16+dynamic loss scaling on T4.

    The returned dictionary is consumed by ``TrainingArguments``, DeepSpeed
    config construction and evaluation loading so all three stay consistent.
    """
    device_index = None
    if device is not None:
        try:
            dev = torch.device(device)
            if dev.type == "cuda" and dev.index is not None:
                device_index = int(dev.index)
        except Exception:
            device_index = None

    cap = _capability(device_index)
    if cap is None:
        return {
            "name": "fp32",
            "torch_dtype": torch.float32,
            "bf16": False,
            "fp16": False,
            "is_t4": False,
            "is_a100": False,
            "capability": None,
        }

    major, minor = int(cap[0]), int(cap[1])
    is_t4 = (major, minor) == (7, 5)
    is_ampere_or_newer = major >= 8

    if is_ampere_or_newer:
        return {
            "name": "bf16",
            "torch_dtype": torch.bfloat16,
            "bf16": True,
            "fp16": False,
            "is_t4": False,
            "is_a100": major == 8 and minor == 0,
            "capability": (major, minor),
        }

    # T4 (sm_75) and older CUDA devices use FP16 with dynamic loss scaling.
    return {
        "name": "fp16",
        "torch_dtype": torch.float16,
        "bf16": False,
        "fp16": True,
        "is_t4": is_t4,
        "is_a100": False,
        "capability": (major, minor),
    }


def deepspeed_precision_block(precision: Dict[str, Any]) -> Dict[str, Any]:
    """Return the precision section for a ZeRO-2 DeepSpeed config."""
    if precision.get("bf16"):
        return {"bf16": {"enabled": True}, "communication_data_type": "bf16"}
    if precision.get("fp16"):
        # loss_scale=0 enables dynamic loss scaling (required on T4).
        return {
            "fp16": {
                "enabled": True,
                "loss_scale": 0,
                "initial_scale_power": 16,
                "loss_scale_window": 1000,
                "hysteresis": 2,
                "min_loss_scale": 1,
            }
        }
    return {}


def eval_dtype(device: Optional[Any] = None) -> torch.dtype:
    return detect_precision(device)["torch_dtype"]
