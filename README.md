# nano-decoder-lm

A decoder-only transformer language model built from scratch in PyTorch, covering model architecture, KV-cache inference, sampling controls (temperature, top-k, top-p, and repetition penalty), checkpointing, and extended pre-training.

## Key Features
* **Decoder Transformer Architecture**: Configurable multi-layer causal self-attention decoder (`NanoTransformer`) with residual connections and feed-forward blocks.
* **KV-Cache Support**: Caches past key and value tensors during autoregressive decoding to avoid recomputing attention over prior tokens.
* **Sampling & Generation Controls**: Supports temperature scaling, top-k filtering, top-p (nucleus) sampling, and batch-aware repetition penalty.
* **Checkpointing & Resumption**: Saves and loads model weights, optimizer state, step/loss metadata, and model configuration arguments for seamless training resumption and inference.
* **Extended Pre-Training Pipeline**: Configured in `scripts/run_pretrain.py` with linear warmup, cosine learning rate decay, gradient clipping, periodic evaluation/sampling, and NaN/Inf recovery.

## Project Structure
    nano-decoder-lm/
    ├── src/
    │   ├── model.py          # NanoTransformer decoder architecture & KV-cache
    │   ├── train.py          # Optimizer grouping, LR schedule helpers, train_step & evaluation
    │   ├── checkpoint.py     # Checkpoint save/load utilities
    │   ├── dataset.py        # Binary token dataset loader
    │   └── tokenizer.py      # Tokenizer wrapper
    ├── scripts/
    │   ├── run_pretrain.py   # Extended pre-training entry point
    │   └── generate.py       # Text generation CLI script
    └── tests/                # Unit and integration tests (pytest)

## Setup & Usage

### 1. Environment & Data
Install project dependencies (PyTorch, NumPy, pytest, etc.) and prepare tokenized binary datasets (e.g., `data/processed/train.bin` and `data/processed/val.bin`).

### 2. Extended Pre-Training
Run `scripts/run_pretrain.py` to train with warmup, cosine decay, and periodic checkpointing:

    python scripts/run_pretrain.py \
      --max_steps 20000 \
      --warmup_steps 1000 \
      --learning_rate 3e-4 \
      --min_lr_ratio 0.1 \
      --eval_interval 500 \
      --save_interval 2500

### 3. Text Generation
Run `scripts/generate.py --help` to see available prompt, sampling, and checkpoint options, then generate samples from a saved checkpoint.

### 4. Running Tests
Verify the test suite with:

    pytest
