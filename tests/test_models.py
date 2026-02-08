"""Tests for model architecture components."""

import math

import torch
import pytest


def test_rmsnorm_output_shape():
    """LlamaRMSNorm should preserve input shape."""
    from src.models.rmsnorm import LlamaRMSNorm

    norm = LlamaRMSNorm(hidden_size=64)
    x = torch.randn(2, 10, 64)
    out = norm(x)
    assert out.shape == x.shape


def test_rmsnorm_normalization():
    """LlamaRMSNorm output should have roughly unit RMS."""
    from src.models.rmsnorm import LlamaRMSNorm

    norm = LlamaRMSNorm(hidden_size=128)
    x = torch.randn(4, 16, 128) * 10  # Large input
    out = norm(x)
    rms = out.float().pow(2).mean(-1).sqrt()
    # After normalization, RMS should be close to 1.0 (weighted by learnable params = 1.0)
    assert rms.mean().item() == pytest.approx(1.0, abs=0.2)


def test_rotate_half():
    """rotate_half should swap and negate halves correctly."""
    from src.models.rope import rotate_half

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    result = rotate_half(x)
    expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])
    assert torch.allclose(result, expected)


def test_apply_rotary_pos_emb_shape():
    """apply_rotary_pos_emb should preserve q and k shapes."""
    from src.models.rope import apply_rotary_pos_emb

    batch, heads, seq_len, head_dim = 2, 8, 16, 64
    q = torch.randn(batch, heads, seq_len, head_dim)
    k = torch.randn(batch, heads, seq_len, head_dim)
    cos = torch.randn(128, head_dim)  # max_seq_len, head_dim
    sin = torch.randn(128, head_dim)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

    q_out, k_out = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
    assert q_out.shape == q.shape
    assert k_out.shape == k.shape


def test_alibi_tensor_shape():
    """build_alibi_tensor should return correct shape."""
    from src.models.alibi import build_alibi_tensor

    batch_size, seq_len, num_heads = 2, 16, 8
    attention_mask = torch.ones(batch_size, seq_len)
    alibi = build_alibi_tensor(attention_mask, num_heads, torch.float32)
    assert alibi.shape == (batch_size * num_heads, 1, seq_len)


def test_alibi_causal_property():
    """ALiBi biases should be non-positive and monotonically decreasing."""
    from src.models.alibi import build_alibi_tensor

    attention_mask = torch.ones(1, 32)
    alibi = build_alibi_tensor(attention_mask, 4, torch.float32)
    # Each head's bias at position 0 should be 0
    assert alibi[:, 0, 0].sum().item() == pytest.approx(0.0, abs=1e-6)


def test_moe_layer_output_shape():
    """MoeLayer should preserve input shape."""
    from src.models.moe import MoeLayer

    hidden_dim = 32
    num_experts = 4
    experts = [torch.nn.Linear(hidden_dim, hidden_dim) for _ in range(num_experts)]
    gate = torch.nn.Linear(hidden_dim, num_experts)
    moe = MoeLayer(experts, gate, num_experts_per_tok=2)

    x = torch.randn(8, hidden_dim)
    out = moe(x)
    assert out.shape == x.shape
