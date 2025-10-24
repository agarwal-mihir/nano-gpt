"""
Nano-GPT: A minimal Transformer implementation in PyTorch
"""

from nano_gpt.models.transformer import TransformerModel
from nano_gpt.layers.attention import MultiHeadAttention
from nano_gpt.utils.masking import generate_causal_mask, generate_padding_mask

__version__ = "1.0.0"
__author__ = "Nano-GPT Contributors"

__all__ = [
    "TransformerModel",
    "MultiHeadAttention",
    "generate_causal_mask",
    "generate_padding_mask",
]

