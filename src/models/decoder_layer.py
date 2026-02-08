"""
LLaMA Decoder Layer.

Each decoder layer consists of a multi-head self-attention block and a
feedforward (MLP) block, both preceded by RMSNorm (Pre-Norm architecture)
and wrapped with residual connections.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaMLP

from src.models.rmsnorm import LlamaRMSNorm


class LlamaDecoderLayer(nn.Module):
    """Single LLaMA decoder layer with Pre-Norm residual connections.

    Args:
        config: LLaMA model configuration.
        layer_idx: Index of this layer in the decoder stack.
    """

    def __init__(self, config: LlamaConfig, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, ...]:
        """Forward pass through the decoder layer.

        Args:
            hidden_states: Input tensor of shape ``(batch, seq_len, hidden_size)``.
            attention_mask: Optional attention mask.
            position_ids: Optional position indices.

        Returns:
            Tuple containing the output hidden states.
        """
        residual = hidden_states

        # Pre-Norm before attention
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )
        # Residual connection after attention
        hidden_states = residual + hidden_states

        residual = hidden_states

        # Pre-Norm before feedforward
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        # Residual connection after feedforward
        hidden_states = residual + hidden_states

        return (hidden_states,)
