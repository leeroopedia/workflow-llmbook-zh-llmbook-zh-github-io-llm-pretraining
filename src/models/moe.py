"""
Mixture of Experts (MoE) layer.

A MoE layer routes each token to a subset of expert networks via a learned
gating function. Only the top-k experts (by gate logits) are activated per
token, enabling the model to scale its parameter count without proportionally
increasing compute per forward pass.

Reference:
    Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated
    Mixture-of-Experts Layer" (2017)
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoeLayer(nn.Module):
    """Sparse Mixture of Experts layer with top-k routing.

    Args:
        experts: List of expert modules (e.g., feedforward networks).
        gate: Routing network that produces logits over experts.
        num_experts_per_tok: Number of experts activated per token (top-k).
    """

    def __init__(
        self,
        experts: List[nn.Module],
        gate: nn.Module,
        num_experts_per_tok: int,
    ) -> None:
        super().__init__()
        assert len(experts) > 0
        self.experts = nn.ModuleList(experts)
        self.gate = gate
        self.num_experts_per_tok = num_experts_per_tok

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Route inputs through top-k experts and aggregate outputs.

        Args:
            inputs: Input tensor of shape ``(batch_size, seq_len, hidden_dim)``
                or ``(num_tokens, hidden_dim)``.

        Returns:
            Weighted sum of expert outputs, same shape as inputs.
        """
        gate_logits = self.gate(inputs)
        # Select top-k experts per token
        weights, selected_experts = torch.topk(
            gate_logits, self.num_experts_per_tok
        )
        # Normalize weights via softmax over selected experts
        weights = F.softmax(weights, dim=1, dtype=torch.float).to(inputs.dtype)

        results = torch.zeros_like(inputs)
        for i, expert in enumerate(self.experts):
            batch_idx, nth_expert = torch.where(selected_experts == i)
            results[batch_idx] += weights[batch_idx, nth_expert, None] * expert(
                inputs[batch_idx]
            )
        return results
