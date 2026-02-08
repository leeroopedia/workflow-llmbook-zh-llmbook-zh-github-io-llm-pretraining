"""
LLaMA Causal Language Model.

Extends the base LLaMA model with a language modeling head for next-token
prediction. Computes the causal LM loss by shifting logits and labels so that
each position predicts the next token.
"""

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaPreTrainedModel

from src.models.llama import LlamaModel


class LlamaForCausalLM(LlamaPreTrainedModel):
    """LLaMA model with a causal language modeling head.

    The LM head is a linear projection from hidden states to vocabulary logits.
    During training, the loss is computed using cross-entropy on shifted
    predictions (position t predicts token at position t+1).

    Args:
        config: LLaMA model configuration.
    """

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__(config)
        self.model = LlamaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        """Forward pass with optional causal LM loss computation.

        Args:
            input_ids: Token IDs of shape ``(batch, seq_len)``.
            attention_mask: Optional attention mask.
            position_ids: Optional position indices.
            labels: Optional target token IDs for loss computation.
                Shape ``(batch, seq_len)``.

        Returns:
            ``CausalLMOutputWithPast`` with loss (if labels given) and logits.
        """
        # Get hidden states from the base model
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states).float()

        loss = None
        if labels is not None:
            # Shift logits and labels for next-token prediction:
            # logits at positions [0, T-2] predict labels at positions [1, T-1]
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fct = CrossEntropyLoss()
            # Flatten across batch and sequence dimensions
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        return CausalLMOutputWithPast(loss=loss, logits=logits)
