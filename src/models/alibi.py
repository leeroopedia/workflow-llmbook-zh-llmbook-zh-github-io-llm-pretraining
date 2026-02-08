"""
ALiBi (Attention with Linear Biases) position encoding.

ALiBi adds a static, non-learned linear bias to attention scores that penalizes
distant tokens. Each attention head receives a different slope, allowing heads
to specialize on different context ranges. This method requires no learned
position embeddings and generalizes well to longer sequences at inference time.

Reference:
    Press et al., "Train Short, Test Long: Attention with Linear Biases
    Enables Input Length Extrapolation" (2022)
"""

import math

import torch


def build_alibi_tensor(
    attention_mask: torch.Tensor,
    num_heads: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the ALiBi attention bias tensor.

    Args:
        attention_mask: Binary mask of shape ``(batch_size, seq_length)``.
        num_heads: Number of attention heads.
        dtype: Target dtype for the output tensor.

    Returns:
        ALiBi bias tensor of shape ``(batch_size * num_heads, 1, seq_length)``.
    """
    batch_size, seq_length = attention_mask.shape
    closest_power_of_2 = 2 ** math.floor(math.log2(num_heads))
    base = torch.tensor(
        2 ** (-(2 ** -(math.log2(closest_power_of_2) - 3))),
        device=attention_mask.device,
        dtype=torch.float32,
    )
    powers = torch.arange(
        1, 1 + closest_power_of_2, device=attention_mask.device, dtype=torch.int32
    )
    slopes = torch.pow(base, powers)

    if closest_power_of_2 != num_heads:
        # Handle non-power-of-2 head counts with interleaved extra slopes
        extra_base = torch.tensor(
            2 ** (-(2 ** -(math.log2(2 * closest_power_of_2) - 3))),
            device=attention_mask.device,
            dtype=torch.float32,
        )
        num_remaining_heads = min(
            closest_power_of_2, num_heads - closest_power_of_2
        )
        extra_powers = torch.arange(
            1,
            1 + 2 * num_remaining_heads,
            2,
            device=attention_mask.device,
            dtype=torch.int32,
        )
        slopes = torch.cat([slopes, torch.pow(extra_base, extra_powers)], dim=0)

    # Compute relative distances from the attention mask
    arange_tensor = (
        (attention_mask.cumsum(dim=-1) - 1) * attention_mask
    )[:, None, :]
    # Scale distances by per-head slopes
    alibi = slopes[..., None] * arange_tensor
    return alibi.reshape(batch_size * num_heads, 1, seq_length).to(dtype)
