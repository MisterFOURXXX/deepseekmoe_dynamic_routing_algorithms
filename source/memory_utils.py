"""Memory cleanup helpers.

Process restart is the primary fix for fragmentation and DeepSpeed buffer
accumulation after stage-boundary expert compaction.  Within a process these
helpers release references and call one ``empty_cache`` at cleanup/exit time;
they are never called every N training steps.
"""
from __future__ import annotations

import gc
import os

import torch

from .precision_utils import barrier, distributed_info


def process_tree_pss_gb():
    """Return proportional-set-size memory of this process tree in GiB.

    PSS divides shared pages among the processes that map them, so summing PSS
    over the launcher/worker tree does not double-count shared libraries or
    memory-mapped datasets the way summed RSS does.  Falls back to USS/RSS only
    when ``memory_full_info`` is unavailable for a process.
    """
    try:
        import psutil
    except Exception:
        return 0.0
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
    return float(total_bytes) / (1024.0 ** 3)


def clear_cached_data():
    """Drop Python garbage and CUDA allocator cache once (all ranks)."""
    gc.collect()
    barrier()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()


def clear_gpu_memory(reset_peak: bool = False):
    """Compatibility helper: one-time CUDA cleanup at process boundaries.

    Not for periodic use inside the training loop under ZeRO-2.
    """
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()


def cleanup_trainer(trainer):
    """Release trainer callbacks/hooks/model/optimizer references before exit."""
    if trainer is None:
        return
    # Callback-owned hooks and gate references.
    callbacks = list(getattr(trainer, "callback_handler", None).callbacks) if getattr(trainer, "callback_handler", None) is not None else []
    callbacks += list(getattr(trainer, "callbacks", None) or [])
    for callback in callbacks:
        remove = getattr(callback, "_remove_hooks", None)
        if callable(remove):
            try:
                remove()
            except Exception:
                pass
        for attr in ("gates", "hooks"):
            value = getattr(callback, attr, None)
            if isinstance(value, list):
                value.clear()

    for attr in ("optimizer", "lr_scheduler", "model", "model_wrapped"):
        if hasattr(trainer, attr):
            try:
                setattr(trainer, attr, None)
            except Exception:
                pass
    if hasattr(trainer, "deepspeed"):
        try:
            trainer.deepspeed = None
        except Exception:
            pass

    gc.collect()
    barrier()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()


def relaunch_process(command=None) -> bool:
    """Replace the current process with a fresh next-stage command.

    ``command`` may be a shell-style string or a sequence.  It is intentionally
    opt-in: callers set ``RELAUNCH_COMMAND`` / ``DEEPSEEK_NEXT_STAGE_COMMAND``
    when they want a stage-boundary process restart (for example, a fresh
    fine-tuning or evaluation process).  Returns ``False`` when no command is
    configured; otherwise the current process is replaced and this call does
    not return.
    """
    if not command:
        return False
    import shlex
    import subprocess
    import sys

    if isinstance(command, str):
        args = shlex.split(command, posix=(os.name != "nt"))
    else:
        args = [str(part) for part in command]
    if not args:
        return False
    env = os.environ.copy()
    # Never loop the same next-stage command recursively.
    env.pop("DEEPSEEK_NEXT_STAGE_COMMAND", None)
    env.pop("RELAUNCH_COMMAND", None)
    print(f"[stage] Launching fresh process: {' '.join(args)}", flush=True)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    try:
        os.execvpe(args[0], args, env)
    except OSError:
        # Windows consoles sometimes reject execvpe; spawn and exit cleanly.
        subprocess.Popen(args, env=env)
        raise SystemExit(0)


__all__ = [
    "cleanup_trainer",
    "clear_cached_data",
    "clear_gpu_memory",
    "process_tree_pss_gb",
    "relaunch_process",
]
