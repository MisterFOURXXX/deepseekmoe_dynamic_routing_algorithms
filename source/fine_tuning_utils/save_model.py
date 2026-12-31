import os

from ..checkpoint_metadata import model_metadata_json, save_model_and_tokenizer_rank0
from ..precision_utils import is_rank_zero


def save_finetuned_model(trainer, output_dir, metadata=None):
    """Save fine-tuned model+tokenizer on rank 0 with a distributed barrier."""
    final_output_dir = os.path.join(output_dir, "final")
    os.makedirs(final_output_dir, exist_ok=True)
    model = getattr(trainer, "model", None)
    tokenizer = getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None)
    if model is None:
        raise RuntimeError("Trainer has no model to save")
    meta = metadata
    if meta is None:
        unwrapped = model.module if hasattr(model, "module") else model
        meta = model_metadata_json(unwrapped)
    save_model_and_tokenizer_rank0(model, tokenizer, final_output_dir, metadata=meta)
    if is_rank_zero():
        print(f"Fine-tuned model and tokenizer saved to: {final_output_dir}")
    return final_output_dir
