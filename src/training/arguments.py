"""
Training argument definitions for LLM pre-training.

Extends HuggingFace ``TrainingArguments`` with pre-training-specific fields
such as the dataset path, model identifier, and context window size.
"""

from dataclasses import dataclass

from transformers import TrainingArguments
from transformers.hf_argparser import HfArg


@dataclass
class Arguments(TrainingArguments):
    """Extended training arguments for causal LM pre-training.

    Inherits all standard HuggingFace ``TrainingArguments`` fields (learning
    rate, batch size, gradient accumulation, output directory, etc.) and adds
    the following pre-training-specific parameters.
    """

    model_name_or_path: str = HfArg(
        default=None,
        help="HuggingFace model name or local path, e.g. 'meta-llama/Llama-2-7b-hf'.",
    )
    dataset: str = HfArg(
        default="",
        help="Path to the training data file (plain text, one document per line).",
    )
    model_max_length: int = HfArg(
        default=2048,
        help="Maximum sequence (block) length for tokenization and chunking.",
    )
    save_only_model: bool = HfArg(
        default=True,
        help="Save only model weights in checkpoints (skip optimizer state).",
    )
    bf16: bool = HfArg(
        default=True,
        help="Use BF16 mixed-precision training.",
    )
