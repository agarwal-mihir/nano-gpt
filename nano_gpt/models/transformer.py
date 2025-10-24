"""Transformer model wrapper"""

import torch
import torch.nn as nn

from nano_gpt.layers.encoder_decoder import Transformer


class TransformerModel(nn.Module):
    """
    Wrapper class for the Transformer model.
    
    Args:
        src_vocab_size: Size of source vocabulary
        tgt_vocab_size: Size of target vocabulary
        d_model: Model dimension
        num_heads: Number of attention heads
        hidden_dim: Hidden dimension for feed-forward network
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
        super(TransformerModel, self).__init__()
        self.transformer = Transformer(
            src_vocab_size,
            tgt_vocab_size,
            d_model,
            num_heads,
            hidden_dim,
            num_layers,
            max_len,
            dropout
        )

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Forward pass through the transformer.
        
        Args:
            src: Source sequence (batch_size, src_seq_len)
            tgt: Target sequence (batch_size, tgt_seq_len)
            src_mask: Source mask (optional)
            tgt_mask: Target mask (optional)
            
        Returns:
            Output logits (batch_size, tgt_seq_len, tgt_vocab_size)
        """
        return self.transformer(src, tgt, src_mask, tgt_mask)


if __name__ == "__main__":
    # Example usage
    model = TransformerModel(
        src_vocab_size=10000,
        tgt_vocab_size=10000,
        d_model=512,
        num_heads=8,
        hidden_dim=2048,
        num_layers=6,
        max_len=5000,
        dropout=0.1
    )
    print(model)

