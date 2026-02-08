#!/usr/bin/env python3
"""
LLM Pre-training entry point.

Launches causal language model pre-training using HuggingFace Trainer with
LLaMA-style architecture, FlashAttention-2, and BF16 mixed precision.

Usage:
    # Single GPU
    python scripts/train.py \\
        --model_name_or_path meta-llama/Llama-2-7b-hf \\
        --dataset data/corpus.txt \\
        --output_dir outputs/pretrain \\
        --per_device_train_batch_size 4 \\
        --gradient_accumulation_steps 8 \\
        --num_train_epochs 1

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=8 scripts/train.py \\
        --model_name_or_path meta-llama/Llama-2-7b-hf \\
        --dataset data/corpus.txt \\
        --output_dir outputs/pretrain

    # With DeepSpeed
    deepspeed --num_gpus=8 scripts/train.py \\
        --deepspeed config/ds_config.json \\
        --model_name_or_path meta-llama/Llama-2-7b-hf \\
        --dataset data/corpus.txt \\
        --output_dir outputs/pretrain

    # Show all options
    python scripts/train.py --help
"""

import logging
import sys

# Ensure the project root is on the Python path
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.trainer import run_pretraining

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def main() -> None:
    run_pretraining()


if __name__ == "__main__":
    main()
