"""
RMSNorm (Root Mean Square Layer Normalization) for LLaMA.

RMSNorm is a simplification of LayerNorm that only re-scales the input by
the root mean square of its elements, without re-centering (no mean subtraction).
This provides more stable training at scale compared to standard LayerNorm.

Reference:
    Zhang & Sennrich, "Root Mean Square Layer Normalization" (2019)
"""

import torch
import torch.nn as nn


class LlamaRMSNorm(nn.Module):
    """RMSNorm normalization layer as used in LLaMA.

    Args:
        hidden_size: Dimensionality of the input features.
        eps: Small constant for numerical stability in the denominator.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply RMSNorm to the input tensor.

        Args:
            hidden_states: Input tensor of shape ``(..., hidden_size)``.

        Returns:
            Normalized tensor of the same shape, rescaled by learnable weights.
        """
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        # Compute the root mean square of hidden states
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # Normalize by RMS and apply learnable scale
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)
