"""
Utility helpers for the pre-training workflow.
"""

import logging
from typing import Dict

import torch

logger = logging.getLogger(__name__)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count total and trainable parameters in a model.

    Args:
        model: PyTorch module.

    Returns:
        Dict with ``"total"`` and ``"trainable"`` parameter counts.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def log_gpu_memory() -> None:
    """Log current GPU memory usage (if CUDA is available)."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1e9
            reserved = torch.cuda.memory_reserved(i) / 1e9
            logger.info(
                "GPU %d: %.2f GB allocated, %.2f GB reserved",
                i,
                allocated,
                reserved,
            )
