"""Training loop and argument configuration for LLM pre-training."""

from src.training.arguments import Arguments
from src.training.trainer import run_pretraining

__all__ = ["Arguments", "run_pretraining"]
