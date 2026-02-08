"""
LLaMA Model (decoder-only transformer).

The LLaMA model consists of an embedding layer, a stack of decoder layers
with RMSNorm + self-attention + MLP, and a final RMSNorm. It produces
contextual hidden states for each input token position.

Reference:
    Touvron et al., "LLaMA: Open and Efficient Foundation Language Models" (2023)
"""

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaPreTrainedModel

from src.models.decoder_layer import LlamaDecoderLayer
from src.models.rmsnorm import LlamaRMSNorm


class LlamaModel(LlamaPreTrainedModel):
    """LLaMA decoder-only transformer model.

    Args:
        config: LLaMA model configuration specifying architecture hyperparameters.
    """

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.padding_idx = config.pad_token_id

        # Token embedding table
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        # Stack of decoder layers
        self.layers = nn.ModuleList(
            [
                LlamaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        # Final normalization
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Causal mask
        causal_mask = torch.full(
            (config.max_position_embeddings, config.max_position_embeddings),
            fill_value=True,
            dtype=torch.bool,
        )

        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        """Forward pass through the LLaMA model.

        Args:
            input_ids: Token IDs of shape ``(batch, seq_len)``.
            attention_mask: Optional attention mask of shape ``(batch, seq_len)``.
            position_ids: Optional position indices of shape ``(batch, seq_len)``.
            inputs_embeds: Optional pre-computed embeddings. If provided,
                ``input_ids`` is ignored.

        Returns:
            ``BaseModelOutputWithPast`` containing the final hidden states.
        """
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )[0]

        # Final RMSNorm
        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(last_hidden_state=hidden_states)
