# Nano-GPT

A minimal, clean implementation of the Transformer architecture from scratch using PyTorch. This implementation follows the original "Attention is All You Need" paper and incorporates modern best practices for training stability.

## Masked Attention Implementation

The masked attention in this implementation is **correct and follows standard practices**:

### Causal Masking
- Uses lower triangular mask to prevent attending to future positions
- Applied in decoder self-attention for autoregressive generation
- Each position can only attend to current and previous positions

### Padding Masking
- Masks out padding tokens (default: token ID 0)
- Prevents model from attending to padding positions
- Properly broadcasts across attention heads

### Implementation Details
- Masks are applied **before** softmax by setting masked positions to -1e9
- Supports both 3D and 4D mask shapes with automatic broadcasting
- Causal and padding masks can be combined for decoder attention

## Architecture

This implementation includes a complete encoder-decoder transformer with the following components:

- **Multi-Head Attention**: Scaled dot-product attention with multiple parallel heads
- **Transformer Encoder**: Stack of encoder layers with self-attention and feed-forward blocks
- **Transformer Decoder**: Stack of decoder layers with masked self-attention, cross-attention, and feed-forward blocks
- **Layer Normalization**: Pre-layer normalization (Pre-LN) architecture for improved training stability
- **Positional Encoding**: Sinusoidal positional embeddings for sequence position awareness
- **Masking**: Support for causal masking (autoregressive generation) and padding masks

## Features

- Clean, modular, and well-documented implementation
- Professional package structure with proper imports
- Pre-LN architecture for better gradient flow and training stability
- Proper attention masking for variable-length sequences
- Causal attention in decoder to prevent attending to future tokens
- Fully differentiable with complete gradient computation support
- No external dependencies beyond PyTorch
- Comprehensive examples and tests included

## Project Structure

```
nano-gpt/
├── nano_gpt/                  # Main package
│   ├── __init__.py           # Package initialization
│   ├── models/               # Model definitions
│   │   ├── __init__.py
│   │   └── transformer.py    # TransformerModel class
│   ├── layers/               # Layer implementations
│   │   ├── __init__.py
│   │   ├── attention.py      # Multi-head attention
│   │   ├── embedding.py      # Token and positional embeddings
│   │   ├── normalization.py  # Layer normalization
│   │   └── encoder_decoder.py # Encoder/Decoder layers
│   └── utils/                # Utility functions
│       ├── __init__.py
│       └── masking.py        # Mask generation utilities
├── examples/                  # Usage examples
│   ├── basic_usage.py
│   ├── training_example.py
│   └── masking_example.py
├── tests/                     # Unit tests
│   ├── test_model.py
│   └── test_attention.py
├── setup.py                   # Package setup
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

## Installation

### Option 1: Install as a package
```bash
pip install -e .
```

### Option 2: Install dependencies only
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

```python
from nano_gpt import TransformerModel

# Create a transformer model
model = TransformerModel(
    src_vocab_size=10000,  # Source vocabulary size
    tgt_vocab_size=10000,  # Target vocabulary size
    d_model=512,           # Model embedding dimension
    num_heads=8,           # Number of attention heads
    hidden_dim=2048,       # Feed-forward hidden dimension
    num_layers=6,          # Number of encoder/decoder layers
    max_len=5000,          # Maximum sequence length
    dropout=0.1            # Dropout probability
)

# Forward pass
import torch
src = torch.randint(0, 10000, (2, 10))  # (batch_size, src_seq_len)
tgt = torch.randint(0, 10000, (2, 8))   # (batch_size, tgt_seq_len)
output = model(src, tgt)  # (batch_size, tgt_seq_len, tgt_vocab_size)
```

### Training Example

```python
import torch.nn as nn
import torch.optim as optim

# Define loss and optimizer
criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98))

# Training step
model.train()
optimizer.zero_grad()

# Forward pass (teacher forcing)
output = model(src, tgt[:, :-1])

# Compute loss
loss = criterion(output.reshape(-1, output.size(-1)), tgt[:, 1:].reshape(-1))

# Backward pass
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

### Custom Masking

```python
from nano_gpt import generate_causal_mask, generate_padding_mask

# Generate causal mask for decoder
tgt_mask = generate_causal_mask(tgt_seq_len)  # (1, 1, seq_len, seq_len)

# Generate padding mask (0 indicates padding tokens)
src_mask = generate_padding_mask(src, pad_token_id=0)  # (batch_size, 1, seq_len)

# Use custom masks
output = model(src, tgt, src_mask=src_mask, tgt_mask=tgt_mask)
```

## Examples

Run the provided examples to see the model in action:

```bash
# Basic usage
python examples/basic_usage.py

# Training example
python examples/training_example.py

# Masking demonstration
python examples/masking_example.py
```

## Testing

Run unit tests to verify the implementation:

```bash
# Test model
python tests/test_model.py

# Test attention
python tests/test_attention.py
```

## Requirements

- Python 3.8 or higher
- PyTorch 1.9 or higher
- NumPy 1.21 or higher

GPU acceleration (CUDA) is optional but recommended for training.

## Technical Implementation Details

### Pre-Layer Normalization

This implementation uses the Pre-LN architecture where layer normalization is applied before the attention and feed-forward sublayers:

```
x = x + SubLayer(LayerNorm(x))  # Pre-LN
```

This provides better training stability and gradient flow compared to Post-LN.

### Attention Masking

Two types of masks are supported:

1. **Causal Mask**: Lower triangular mask for decoder self-attention to prevent attending to future positions
   ```
   [[1, 0, 0],
    [1, 1, 0],
    [1, 1, 1]]
   ```

2. **Padding Mask**: Binary mask to ignore padding tokens in variable-length sequences
   ```
   [[True, True, True, False, False]]  # Last two tokens are padding
   ```

Masks are automatically generated if not provided, using 0 as the default padding token ID.

### Scaled Dot-Product Attention

The attention mechanism follows the standard formula:

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

where `d_k` is the dimension of the key vectors (`d_model / num_heads`).

## Architecture Hyperparameters

The default configuration follows the "base" model from the original paper:

| Parameter | Default Value | Description |
|-----------|---------------|-------------|
| d_model | 512 | Model dimension |
| num_heads | 8 | Number of attention heads |
| hidden_dim | 2048 | Feed-forward hidden dimension (typically 4x d_model) |
| num_layers | 6 | Number of encoder and decoder layers |
| dropout | 0.1 | Dropout probability |
| max_len | 5000 | Maximum sequence length |

## References

- Vaswani, A., et al. (2017). "Attention is All You Need". NeurIPS.
- Modern transformer best practices: Pre-LN, proper weight initialization, and gradient flow optimization.

## License

This is an educational implementation. Feel free to use and modify for learning purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
