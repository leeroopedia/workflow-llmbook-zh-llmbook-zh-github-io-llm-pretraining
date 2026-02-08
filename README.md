# LLM Pre-training with LLaMA Architecture

> End-to-end causal language model pre-training using HuggingFace Trainer with LLaMA-style architecture, FlashAttention-2, and BF16 mixed precision.

## Overview

### What is this?

A complete workflow for pre-training a large language model from scratch (or continuing from an existing checkpoint). It takes raw text data and produces a base model capable of next-token prediction, which can then be fine-tuned for downstream tasks. The implementation follows the LLaMA architecture with modern components like RMSNorm, Rotary Position Embeddings (RoPE), and SwiGLU feedforward networks.

### Why use this?

Pre-training a language model involves multiple interconnected steps — data preparation, model architecture, loss computation, training orchestration, and checkpointing — that must work together correctly. This workflow provides a clean, documented implementation of each step with sensible defaults, so you can focus on your data and experiment configuration rather than boilerplate.

### When to use this?

Use this workflow when you need to:

- Pre-train a causal language model on a custom text corpus
- Continue pre-training an existing base model on domain-specific data
- Understand how LLaMA-style model pre-training works end to end
- Prototype training configurations before scaling up

**Example use cases:**
- Pre-training a domain-specific base model on scientific or legal text
- Continued pre-training of LLaMA-2 on a new language corpus
- Educational exploration of transformer architecture components (RMSNorm, RoPE, ALiBi, MoE)

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+ with CUDA support
- GPU with at least 16 GB VRAM (for 7B models with BF16)
- HuggingFace access token (for gated models like LLaMA-2)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-llmbook-zh-llmbook-zh-github-io-llm-pretraining.git
cd workflow-llmbook-zh-llmbook-zh-github-io-llm-pretraining
pip install -r requirements.txt
```

### Basic Usage

```bash
# Single GPU pre-training
python scripts/train.py \
    --model_name_or_path meta-llama/Llama-2-7b-hf \
    --dataset data/corpus.txt \
    --output_dir outputs/pretrain \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --num_train_epochs 1

# Multi-GPU with torchrun
torchrun --nproc_per_node=8 scripts/train.py \
    --model_name_or_path meta-llama/Llama-2-7b-hf \
    --dataset data/corpus.txt \
    --output_dir outputs/pretrain

# Inspect a model checkpoint
python scripts/inspect_model.py --model_name_or_path meta-llama/Llama-2-7b-hf
```

---

## Project Structure

```
workflow-llmbook-zh-llmbook-zh-github-io-llm-pretraining/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── pt_dataset.py         # Tokenize, concatenate, chunk into blocks
│   ├── models/
│   │   ├── __init__.py
│   │   ├── rmsnorm.py            # RMSNorm layer
│   │   ├── rope.py               # Rotary Position Embeddings
│   │   ├── alibi.py              # ALiBi position encoding
│   │   ├── moe.py                # Mixture of Experts layer
│   │   ├── decoder_layer.py      # LLaMA decoder layer (Pre-Norm)
│   │   ├── llama.py              # LLaMA base model
│   │   └── causal_lm.py          # Causal LM head + loss computation
│   ├── training/
│   │   ├── __init__.py
│   │   ├── arguments.py          # Extended TrainingArguments
│   │   └── trainer.py            # Pre-training orchestration
│   └── utils/
│       ├── __init__.py
│       └── helpers.py            # Parameter counting, GPU memory logging
├── scripts/
│   ├── train.py                  # Main training entry point
│   └── inspect_model.py          # Inspect model architecture & params
└── tests/
    ├── __init__.py
    ├── test_models.py            # Tests for RMSNorm, RoPE, ALiBi, MoE
    └── test_dataset.py           # Tests for dataset chunking logic
```

**Why this structure?** The repository is organized by responsibility — model architecture components (`src/models/`), data preparation (`src/data/`), and training logic (`src/training/`) are cleanly separated. This follows standard ML project conventions and makes it easy to modify one concern (e.g., swap the position encoding) without touching others.

---

## Configuration

Training is configured via command-line arguments that extend HuggingFace `TrainingArguments`. A YAML reference config is provided in `config/default.yaml`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name_or_path` | HuggingFace model ID or local checkpoint path | — |
| `dataset` | Path to training text file (one document per line) | — |
| `model_max_length` | Context window / block size for chunking | `2048` |
| `bf16` | Use BF16 mixed-precision training | `true` |
| `save_only_model` | Skip saving optimizer state in checkpoints | `true` |
| `per_device_train_batch_size` | Batch size per GPU | `4` |
| `gradient_accumulation_steps` | Steps before optimizer update | `8` |
| `learning_rate` | Peak learning rate | `2e-5` |
| `lr_scheduler_type` | Learning rate schedule | `cosine` |
| `warmup_ratio` | Fraction of steps for linear warmup | `0.03` |
| `num_train_epochs` | Number of training epochs | `1` |

All standard [HuggingFace TrainingArguments](https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments) are also supported.

---

## Detailed Usage

### Workflow Steps

The pre-training workflow proceeds through five steps:

1. **Dataset Preparation** (`src/data/pt_dataset.py`): Load raw text, tokenize with the model's tokenizer, concatenate all sequences end-to-end, and chunk into fixed-length blocks of `model_max_length` tokens. Labels equal input IDs (self-supervised objective).

2. **Model Initialization** (`src/training/trainer.py`): Load a LLaMA-style causal LM from a HuggingFace checkpoint with FlashAttention-2 enabled. The architecture uses RMSNorm, RoPE, and SwiGLU feedforward networks.

3. **Loss Computation** (`src/models/causal_lm.py`): Compute next-token prediction loss. Logits are shifted by one position so position *t* predicts token *t+1*. Cross-entropy is applied over the flattened sequence.

4. **Training Loop** (`src/training/trainer.py`): HuggingFace `Trainer` handles distributed training, gradient accumulation, mixed precision, learning rate scheduling, and periodic checkpointing.

5. **Checkpoint Saving**: After training completes, the final model checkpoint and trainer state are saved to `{output_dir}/checkpoint-final`.

### Architecture Components

The `src/models/` directory contains reference implementations of key LLaMA building blocks:

| Component | File | Description |
|-----------|------|-------------|
| **RMSNorm** | `rmsnorm.py` | Root Mean Square normalization (replaces LayerNorm) |
| **RoPE** | `rope.py` | Rotary Position Embeddings for relative position encoding |
| **ALiBi** | `alibi.py` | Attention with Linear Biases (alternative position encoding) |
| **MoE** | `moe.py` | Sparse Mixture of Experts with top-k routing |
| **Decoder Layer** | `decoder_layer.py` | Pre-Norm transformer block (attention + FFN + residuals) |
| **LLaMA Model** | `llama.py` | Full decoder stack with embedding and final norm |
| **Causal LM** | `causal_lm.py` | LM head + shifted cross-entropy loss |

### Advanced Options

```bash
# DeepSpeed ZeRO-3 for large models
deepspeed --num_gpus=8 scripts/train.py \
    --deepspeed config/ds_config.json \
    --model_name_or_path meta-llama/Llama-2-7b-hf \
    --dataset data/corpus.txt \
    --output_dir outputs/pretrain

# Gradient checkpointing to reduce memory
python scripts/train.py \
    --model_name_or_path meta-llama/Llama-2-7b-hf \
    --dataset data/corpus.txt \
    --output_dir outputs/pretrain \
    --gradient_checkpointing true

# Custom learning rate and schedule
python scripts/train.py \
    --model_name_or_path meta-llama/Llama-2-7b-hf \
    --dataset data/corpus.txt \
    --output_dir outputs/pretrain \
    --learning_rate 3e-4 \
    --lr_scheduler_type cosine \
    --warmup_steps 1000
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. Docstrings use Google-style formatting.

---

## References

- [LLMBook-zh](https://github.com/LLMBook-zh/LLMBook-zh.github.io) — Source textbook with code examples
- [A Survey of Large Language Models](https://arxiv.org/abs/2303.18223) — Comprehensive LLM survey paper
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) — Trainer and model documentation
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) — Original LLaMA paper
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — RoPE paper

---

## License

This project is provided for educational purposes. See the [LLMBook-zh repository](https://github.com/LLMBook-zh/LLMBook-zh.github.io) for original licensing terms.
