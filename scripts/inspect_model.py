#!/usr/bin/env python3
"""
Inspect a LLaMA model checkpoint: print architecture, parameter count, and config.

Usage:
    python scripts/inspect_model.py --model_name_or_path meta-llama/Llama-2-7b-hf
    python scripts/inspect_model.py --model_name_or_path outputs/pretrain/checkpoint-final
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="HuggingFace model name or path to local checkpoint.",
    )
    args = parser.parse_args()

    logger.info("Loading config from: %s", args.model_name_or_path)
    config = AutoConfig.from_pretrained(args.model_name_or_path)

    print("\n=== Model Configuration ===")
    print(f"  Architecture:       {config.architectures}")
    print(f"  Hidden size:        {config.hidden_size}")
    print(f"  Intermediate size:  {config.intermediate_size}")
    print(f"  Num layers:         {config.num_hidden_layers}")
    print(f"  Num attention heads:{config.num_attention_heads}")
    print(f"  Vocab size:         {config.vocab_size}")
    print(f"  Max position embs:  {config.max_position_embeddings}")
    print(f"  RMS norm eps:       {config.rms_norm_eps}")

    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    print(f"\n=== Tokenizer ===")
    print(f"  Vocab size:  {tokenizer.vocab_size}")
    print(f"  Model max length: {tokenizer.model_max_length}")

    logger.info("Loading model (meta-device for parameter counting)...")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== Parameters ===")
    print(f"  Total:     {total_params:,} ({total_params / 1e9:.2f}B)")
    print(f"  Trainable: {trainable_params:,} ({trainable_params / 1e9:.2f}B)")

    print("\n=== Layer Breakdown ===")
    for name, module in model.named_children():
        n_params = sum(p.numel() for p in module.parameters())
        print(f"  {name}: {n_params:,} params")

    logger.info("Done.")


if __name__ == "__main__":
    main()
