"""
Pre-training orchestration using HuggingFace Trainer.

Parses command-line arguments, loads the tokenizer and model, prepares the
dataset, and runs training with automatic distributed training support,
mixed-precision, and checkpointing.
"""

import logging

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
)

from src.data.pt_dataset import PTDataset
from src.training.arguments import Arguments

logger = logging.getLogger(__name__)


def run_pretraining() -> None:
    """Parse arguments and execute the full pre-training workflow.

    Steps:
        1. Parse CLI arguments into an ``Arguments`` dataclass.
        2. Load the tokenizer from the specified model checkpoint.
        3. Load the causal LM (with FlashAttention-2 if available).
        4. Construct the ``PTDataset`` (tokenize, concatenate, chunk).
        5. Run training via HuggingFace ``Trainer``.
        6. Save the final checkpoint and trainer state.
    """
    # Step 1: Parse arguments
    parser = HfArgumentParser(Arguments)
    args: Arguments = parser.parse_args_into_dataclasses()[0]
    logger.info("Model: %s", args.model_name_or_path)
    logger.info("Dataset: %s", args.dataset)
    logger.info("Block size: %d", args.model_max_length)

    # Step 2: Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        model_max_length=args.model_max_length,
        padding_side="right",
        add_eos_token=False,
    )
    logger.info("Tokenizer loaded (vocab size: %d)", tokenizer.vocab_size)

    # Step 3: Load model with FlashAttention-2
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        attn_implementation="flash_attention_2",
    )
    logger.info(
        "Model loaded: %.1fM parameters",
        sum(p.numel() for p in model.parameters()) / 1e6,
    )

    # Step 4: Prepare dataset
    train_dataset = PTDataset(args, tokenizer)

    # Step 5: Train
    trainer = Trainer(
        model=model,
        args=args,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
    )
    trainer.train()

    # Step 6: Save final checkpoint
    final_dir = args.output_dir + "/checkpoint-final"
    trainer.save_model(final_dir)
    trainer.save_state()
    logger.info("Training complete. Final checkpoint saved to %s", final_dir)
