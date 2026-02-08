"""
Pre-training dataset: tokenize, concatenate, and chunk text into fixed-length blocks.

The dataset loads raw text files, tokenizes them with a HuggingFace tokenizer,
concatenates all token sequences end-to-end, and splits the result into
fixed-length blocks matching the model's context window. This avoids wasting
compute on padding tokens and ensures every training sample is fully packed.
"""

import logging
from itertools import chain
from typing import Any, Dict, List

import torch
from datasets import load_dataset
from torch import Tensor
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


class PTDataset:
    """Pre-training dataset with tokenization, concatenation, and chunking.

    Args:
        args: Training arguments containing ``dataset`` (file path) and
            ``model_max_length`` (block size for chunking).
        tokenizer: HuggingFace tokenizer for encoding text.

    Attributes:
        input_ids: List of tensors, each of shape ``(block_size,)``.
        labels: Copy of ``input_ids`` (self-supervised next-token prediction).
    """

    def __init__(self, args: Any, tokenizer: PreTrainedTokenizer) -> None:
        self.args = args
        self.block_size = self.args.model_max_length
        self.tokenizer = tokenizer
        self.input_ids = self.process()
        self.input_ids = self.group_texts(self.input_ids)
        self.labels = self.input_ids.copy()
        logger.info(
            "PTDataset ready: %d blocks of %d tokens",
            len(self.input_ids),
            self.block_size,
        )

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> Dict[str, Tensor]:
        return dict(input_ids=self.input_ids[i], labels=self.labels[i])

    def encode(self, examples: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
        """Tokenize a batch of text examples.

        Args:
            examples: Dict with a ``"text"`` key containing raw strings.

        Returns:
            Dict with ``"input_ids"`` and ``"attention_mask"`` from the tokenizer.
        """
        output = self.tokenizer(examples["text"], truncation=True)
        return output

    def group_texts(self, examples: List[Tensor]) -> List[Tensor]:
        """Concatenate token sequences and split into fixed-length blocks.

        All input tensors are concatenated end-to-end. The resulting stream is
        then split into chunks of ``block_size`` tokens. Any trailing tokens
        that do not fill a complete block are discarded.

        Args:
            examples: List of 1D token ID tensors of varying lengths.

        Returns:
            List of tensors, each of shape ``(block_size,)``.
        """
        concatenated_examples = list(chain(*examples))
        total_length = len(concatenated_examples)
        if total_length >= self.block_size:
            total_length = (total_length // self.block_size) * self.block_size
        result = [
            torch.stack(concatenated_examples[i : i + self.block_size])
            for i in range(0, total_length, self.block_size)
        ]
        return result

    def process(self) -> List[Tensor]:
        """Load dataset, tokenize, and collect non-empty token sequences.

        Returns:
            List of 1D tensors containing token IDs.
        """
        input_ids: List[Tensor] = []
        list_data_dict = load_dataset("text", data_files=self.args.dataset)["train"]
        tokenized_dataset = list_data_dict.map(
            self.encode,
            batched=True,
            remove_columns="text",
        )
        for example in tokenized_dataset:
            if len(example["input_ids"]) > 0:
                input_ids.append(torch.tensor(example["input_ids"]))
        logger.info("Tokenized %d non-empty sequences", len(input_ids))
        return input_ids
