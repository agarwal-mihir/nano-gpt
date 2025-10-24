"""Embedding layers"""

import torch
import torch.nn as nn
import math


class InputEmbedding(nn.Module):
    """
    Token embedding layer with scaling.
    
    Args:
        d_model: Model dimension
        vocab_size: Vocabulary size
    """
    
    def __init__(self, d_model, vocab_size):
        super(InputEmbedding, self).__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        """
        Args:
            x: Token indices (batch_size, seq_len)
            
        Returns:
            embeddings: Scaled embeddings (batch_size, seq_len, d_model)
        """
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.
    
    Args:
        d_model: Model dimension
        max_len: Maximum sequence length
        dropout: Dropout probability
    """
    
    def __init__(self, d_model, max_len, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.dropout = nn.Dropout(dropout)
        
        # Create positional encoding matrix
        positional_encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        positional_encoding[:, 0::2] = torch.sin(position * div)
        positional_encoding[:, 1::2] = torch.cos(position * div)
        positional_encoding = positional_encoding.unsqueeze(0)  # (1, max_len, d_model)
        
        # Register as buffer (not a parameter, but part of the module state)
        self.register_buffer('positional_encoding', positional_encoding)
        
    def forward(self, x):
        """
        Add positional encoding to input embeddings.
        
        Args:
            x: Input embeddings (batch_size, seq_len, d_model)
            
        Returns:
            output: Embeddings with positional encoding (batch_size, seq_len, d_model)
        """
        return self.dropout(x + self.positional_encoding[:, :x.size(1)])

