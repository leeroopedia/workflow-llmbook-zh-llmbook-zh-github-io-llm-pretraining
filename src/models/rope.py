"""
Rotary Position Embedding (RoPE) for LLaMA.

RoPE encodes position information by rotating pairs of dimensions in the
query and key vectors. Each pair of dimensions is treated as a 2D subspace
and rotated by an angle proportional to the token position, enabling the
model to capture relative position through the dot product of rotated vectors.

Reference:
    Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021)
"""

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension and negate it.

    Treats each consecutive pair of elements as a 2D subspace and applies
    a 90-degree rotation: ``(x1, x2) -> (-x2, x1)``.

    Args:
        x: Input tensor of shape ``(..., d)`` where ``d`` is even.

    Returns:
        Rotated tensor of the same shape.
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors.

    Args:
        q: Query tensor of shape ``(batch, num_heads, seq_len, head_dim)``.
        k: Key tensor of shape ``(batch, num_heads, seq_len, head_dim)``.
        cos: Cosine values for each position, shape ``(max_seq_len, head_dim)``.
        sin: Sine values for each position, shape ``(max_seq_len, head_dim)``.
        position_ids: Position indices of shape ``(batch, seq_len)``.

    Returns:
        Tuple of rotated ``(q_embed, k_embed)`` tensors.
    """
    # Gather cos/sin values for the given position indices
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    # Apply rotation to each subspace
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
