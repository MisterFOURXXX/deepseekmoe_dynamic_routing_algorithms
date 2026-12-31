"""External compatibility wrapper for the unmodified original baseline.

``source/deepseek_baseline`` is the original research-repository DeepSeekMoE
implementation and must stay untouched.  This module adapts it for the revised
training/fine-tuning/evaluation code without editing any baseline file:

* Chunked shifted cross-entropy in training so the full ``[B, L, V]`` logits
  tensor is never materialised (same memory behaviour as DYNMoE).
* Safe gradient-checkpointing setup compatible with the original baseline
  ``DeepseekModel.forward``.

The baseline's original ``MoEGate`` / ``DeepseekMoE`` math (fixed Top-K
softmax, original load-balance auxiliary loss, ``AddAuxiliaryLoss`` gradient
trick) is preserved unchanged.
"""
from __future__ import annotations

import functools
from typing import Optional

import torch
from torch.nn import CrossEntropyLoss

from transformers.modeling_outputs import CausalLMOutputWithPast

from .deepseek_baseline.model import DeepseekForCausalLM as _BaselineForCausalLM


def enable_gradient_checkpointing(model, use_reentrant: bool = False) -> None:
    """Enable checkpointing identically for baseline and DYNMoE models.

    Guarantees the baseline ``DeepseekModel`` has ``_gradient_checkpointing_func``
    because its original forward calls that attribute directly.  The DYNMoE
    model uses ``torch.utils.checkpoint.checkpoint`` directly and only reads the
    boolean flag.
    """
    try:
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
    except Exception:
        pass

    backbone = getattr(model, "model", None)
    if backbone is not None and hasattr(backbone, "gradient_checkpointing"):
        backbone.gradient_checkpointing = True
        if not hasattr(backbone, "_gradient_checkpointing_func"):
            backbone._gradient_checkpointing_func = functools.partial(
                torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant
            )


class DeepseekForCausalLM(_BaselineForCausalLM):
    """Original baseline causal LM with memory-bounded chunked training loss.

    Only the loss computation path is overridden; the architecture, gate,
    MoE layers and auxiliary-loss gradient trick are inherited unchanged.
    """

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = outputs[0]

        loss = None
        logits = None
        pretraining_tp = int(getattr(self.config, "pretraining_tp", 1) or 1)
        chunked_training_loss = (
            labels is not None and self.training and pretraining_tp == 1
        )
        if chunked_training_loss:
            loss = self._chunked_causal_lm_loss(hidden_states, labels)
        else:
            if pretraining_tp > 1:
                lm_head_slices = self.lm_head.weight.split(
                    self.vocab_size // pretraining_tp, dim=0
                )
                logits = [
                    torch.nn.functional.linear(hidden_states, lm_head_slices[i])
                    for i in range(pretraining_tp)
                ]
                logits = torch.cat(logits, dim=-1)
            else:
                logits = self.lm_head(hidden_states)
            logits = logits.float()
            if labels is not None:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_fct = CrossEntropyLoss()
                shift_logits = shift_logits.view(-1, self.config.vocab_size)
                shift_labels = shift_labels.view(-1).to(shift_logits.device)
                loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def _chunked_causal_lm_loss(self, hidden_states, labels):
        """Shifted cross-entropy in row/chunk slices; no ``[B, L, V]`` logits."""
        loss_fct = CrossEntropyLoss(reduction="sum", ignore_index=-100)
        bsz, seq_len = labels.shape[0], labels.shape[1]
        device = hidden_states.device
        total_loss = hidden_states.sum() * 0.0
        total_tokens = torch.zeros((), dtype=torch.float32, device=device)
        chunk = max(1, int(getattr(self.config, "loss_chunk_size", 256)))
        for row in range(bsz):
            row_hidden = hidden_states[row]
            row_labels = labels[row].reshape(seq_len).to(device)
            for start in range(0, max(seq_len - 1, 0), chunk):
                end = min(start + chunk, seq_len - 1)
                if end <= start:
                    break
                logits = self.lm_head(row_hidden[start:end]).float()
                targets = row_labels[start + 1 : end + 1]
                total_loss = total_loss + loss_fct(logits, targets)
                total_tokens = total_tokens + (targets != -100).sum().to(torch.float32)
        return total_loss / total_tokens.to(total_loss.dtype).clamp_min(1.0)


__all__ = ["DeepseekForCausalLM", "enable_gradient_checkpointing"]
