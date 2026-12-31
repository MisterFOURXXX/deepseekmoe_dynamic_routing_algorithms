import os

from ..checkpoint_metadata import save_model_and_tokenizer_rank0


def save_model_and_tokenizer(trainer, output_dir, metadata=None):
    """Save final model+tokenizer on rank 0 with a barrier.

    At a compacted stage boundary the caller uses
    :func:`checkpoint_metadata.save_model_and_tokenizer_rank0` directly so the
    compacted unwrapped model (not the stale DeepSpeed engine) is written.
    """
    final_output_dir = os.path.join(output_dir, "final")
    os.makedirs(final_output_dir, exist_ok=True)
    model = getattr(trainer, "model", None)
    tokenizer = getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None)
    # Must be called on every rank: rank 0 writes and then all ranks meet at
    # the barrier inside save_model_and_tokenizer_rank0.  Gating this call on
    # ``is_world_process_zero()`` would deadlock the barrier under distributed
    # training.  Under ZeRO-2 the unwrapped parameters are replicated.
    if model is not None:
        saved = save_model_and_tokenizer_rank0(model, tokenizer, final_output_dir, metadata=metadata)
        if saved:
            return saved
    return final_output_dir
