"""Encoder and Decoder layers"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from nano_gpt.layers.embedding import InputEmbedding, PositionalEncoding
from nano_gpt.layers.normalization import LayerNorm
from nano_gpt.layers.attention import MultiHeadAttention
from nano_gpt.utils.masking import generate_causal_mask, generate_padding_mask


class MLP(nn.Module):
    """
    Feed-forward network (MLP) used in transformer layers.
    
    Args:
        d_model: Model dimension
        hidden_dim: Hidden layer dimension
        dropout: Dropout probability
    """
    
    def __init__(self, d_model, hidden_dim, dropout=0.1):
        super(MLP, self).__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            
        Returns:
            output: Output tensor (batch_size, seq_len, d_model)
        """
        return self.dropout(self.fc2(F.relu(self.fc1(x))))


class EncoderLayer(nn.Module):
    """
    Single transformer encoder layer with self-attention and MLP.
    
    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        hidden_dim: MLP hidden dimension
        dropout: Dropout probability
    """
    
    def __init__(self, d_model, num_heads, hidden_dim, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.mlp = MLP(d_model, hidden_dim, dropout)
        self.layer_norm1 = LayerNorm(d_model)
        self.layer_norm2 = LayerNorm(d_model)

    def forward(self, x, src_mask=None):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            src_mask: Source mask (optional)
            
        Returns:
            output: Output tensor (batch_size, seq_len, d_model)
        """
        # Pre-LN: Layer norm before residual connection

        # Multi-head attention
        residual = x
        x = self.layer_norm1(x)
        x = self.attention(x, x, x, src_mask) + residual

        # MLP
        residual = x
        x = self.layer_norm2(x)
        x = self.mlp(x) + residual
        return x


class Encoder(nn.Module):
    """
    Transformer encoder: stack of encoder layers.
    
    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        hidden_dim: MLP hidden dimension
        num_layers: Number of encoder layers
        dropout: Dropout probability
    """
    
    def __init__(self, d_model, num_heads, hidden_dim, num_layers, dropout=0.1):
        super(Encoder, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, hidden_dim, dropout)
            for _ in range(num_layers)
        ])
    
    def forward(self, x, src_mask=None):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            src_mask: Source mask (optional)
            
        Returns:
            output: Output tensor (batch_size, seq_len, d_model)
        """
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class DecoderLayer(nn.Module):
    """
    Single transformer decoder layer with self-attention, cross-attention, and MLP.
    
    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        hidden_dim: MLP hidden dimension
        dropout: Dropout probability
    """
    
    def __init__(self, d_model, num_heads, hidden_dim, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.mlp = MLP(d_model, hidden_dim, dropout)
        self.layer_norm1 = LayerNorm(d_model)
        self.layer_norm2 = LayerNorm(d_model)
        self.layer_norm3 = LayerNorm(d_model)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        """
        Args:
            x: Input tensor (batch_size, tgt_seq_len, d_model)
            enc_output: Encoder output (batch_size, src_seq_len, d_model)
            src_mask: Source mask (optional)
            tgt_mask: Target mask (optional)
            
        Returns:
            output: Output tensor (batch_size, tgt_seq_len, d_model)
        """
        # Pre-LN: Layer norm before residual connection

        # Self-attention
        residual = x
        x = self.layer_norm1(x)
        x = self.self_attention(x, x, x, tgt_mask) + residual

        # Cross-attention
        residual = x
        x = self.layer_norm2(x)
        x = self.cross_attention(x, enc_output, enc_output, src_mask) + residual

        # MLP
        residual = x
        x = self.layer_norm3(x)
        x = self.mlp(x) + residual
        return x


class Decoder(nn.Module):
    """
    Transformer decoder: stack of decoder layers.
    
    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        hidden_dim: MLP hidden dimension
        num_layers: Number of decoder layers
        dropout: Dropout probability
    """
    
    def __init__(self, d_model, num_heads, hidden_dim, num_layers, dropout=0.1):
        super(Decoder, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, hidden_dim, dropout)
            for _ in range(num_layers)
        ])
    
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        """
        Args:
            x: Input tensor (batch_size, tgt_seq_len, d_model)
            enc_output: Encoder output (batch_size, src_seq_len, d_model)
            src_mask: Source mask (optional)
            tgt_mask: Target mask (optional)
            
        Returns:
            output: Output tensor (batch_size, tgt_seq_len, d_model)
        """
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, tgt_mask)
        return x


class Transformer(nn.Module):
    """
    Complete transformer model with encoder and decoder.
    
    Args:
        src_vocab_size: Source vocabulary size
        tgt_vocab_size: Target vocabulary size
        d_model: Model dimension
        num_heads: Number of attention heads
        hidden_dim: MLP hidden dimension
        num_layers: Number of encoder and decoder layers
        max_len: Maximum sequence length
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model,
        num_heads,
        hidden_dim,
        num_layers,
        max_len=5000,
        dropout=0.1
    ):
        super(Transformer, self).__init__()
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Source and target embeddings
        self.src_embedding = InputEmbedding(d_model, src_vocab_size)
        self.tgt_embedding = InputEmbedding(d_model, tgt_vocab_size)
        
        # Positional encodings (can be shared or separate)
        self.src_pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.tgt_pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # Encoder and Decoder
        self.encoder = Encoder(d_model, num_heads, hidden_dim, num_layers, dropout)
        self.decoder = Decoder(d_model, num_heads, hidden_dim, num_layers, dropout)
        
        # Output projection
        self.fc = nn.Linear(d_model, tgt_vocab_size)
        
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Forward pass through the transformer.
        
        Args:
            src: Source sequence (batch_size, src_seq_len)
            tgt: Target sequence (batch_size, tgt_seq_len)
            src_mask: Source mask (optional)
            tgt_mask: Target mask (optional)
            
        Returns:
            output: Output logits (batch_size, tgt_seq_len, tgt_vocab_size)
        """
        # Generate masks from original token sequences (before embedding)
        if src_mask is None:
            src_mask = generate_padding_mask(src)  # (batch_size, 1, src_seq_len)

        # For decoder: combine causal mask with padding mask
        tgt_seq_len = tgt.shape[1]
        if tgt_mask is None:
            causal_mask = generate_causal_mask(tgt_seq_len)  # (1, 1, seq_len, seq_len)
            padding_mask = generate_padding_mask(tgt)  # (batch_size, 1, seq_len)
            # Expand padding mask to match causal mask dimensions
            padding_mask = padding_mask.unsqueeze(1)  # (batch_size, 1, 1, seq_len)
            padding_mask = padding_mask.expand(-1, 1, tgt_seq_len, tgt_seq_len)  # (batch_size, 1, seq_len, seq_len)
            tgt_mask = causal_mask * padding_mask  # (batch_size, 1, seq_len, seq_len)

        # Embed and add positional encoding
        src = self.src_pos_encoding(self.src_embedding(src))
        tgt = self.tgt_pos_encoding(self.tgt_embedding(tgt))

        # Pass through encoder and decoder
        enc_output = self.encoder(src, src_mask)
        dec_output = self.decoder(tgt, enc_output, src_mask, tgt_mask)

        # Project to vocabulary size and return LOGITS (not probabilities)
        output = self.fc(dec_output)
        return output

