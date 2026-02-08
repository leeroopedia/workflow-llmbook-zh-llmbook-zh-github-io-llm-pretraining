"""Tests for the PTDataset chunking logic."""

import torch
import pytest


def test_group_texts_exact_blocks():
    """group_texts should produce exact block-size chunks."""
    from src.data.pt_dataset import PTDataset

    class FakeArgs:
        model_max_length = 4
        dataset = ""

    class FakeTokenizer:
        pass

    # Bypass __init__ to test group_texts directly
    ds = object.__new__(PTDataset)
    ds.block_size = 4

    examples = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6, 7, 8])]
    result = ds.group_texts(examples)
    assert len(result) == 2  # 8 tokens / 4 block_size = 2 blocks
    assert all(t.shape == (4,) for t in result)
    assert result[0].tolist() == [1, 2, 3, 4]
    assert result[1].tolist() == [5, 6, 7, 8]


def test_group_texts_discards_remainder():
    """group_texts should discard trailing tokens that don't fill a block."""
    from src.data.pt_dataset import PTDataset

    ds = object.__new__(PTDataset)
    ds.block_size = 4

    examples = [torch.tensor([1, 2, 3, 4, 5, 6, 7])]  # 7 tokens
    result = ds.group_texts(examples)
    assert len(result) == 1  # Only 1 full block of 4
    assert result[0].tolist() == [1, 2, 3, 4]


def test_group_texts_empty_input():
    """group_texts should return empty list for insufficient tokens."""
    from src.data.pt_dataset import PTDataset

    ds = object.__new__(PTDataset)
    ds.block_size = 10

    examples = [torch.tensor([1, 2, 3])]  # Too few for one block
    result = ds.group_texts(examples)
    assert len(result) == 0
