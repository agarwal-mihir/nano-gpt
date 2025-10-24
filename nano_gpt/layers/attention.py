"""Multi-head attention implementation"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism.
    
    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        dropout: Dropout probability
    """
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.head_dim = d_model // num_heads
        
        self.Q = nn.Linear(d_model, d_model)
        self.K = nn.Linear(d_model, d_model)
        self.V = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(d_model, d_model)
        
    
    def forward(self, q, k, v, mask=None):
        """
        Forward pass for multi-head attention.
        
        Args:
            q: Query tensor (batch_size, seq_len_q, d_model)
            k: Key tensor (batch_size, seq_len_k, d_model)
            v: Value tensor (batch_size, seq_len_v, d_model)
            mask: Attention mask (batch_size, 1, seq_len_q, seq_len_k) or
                  (batch_size, num_heads, seq_len_q, seq_len_k)
                  where 1 = attend, 0 = don't attend (ignore)
                  
        Returns:
            output: Attention output (batch_size, seq_len_q, d_model)
        """
        batch_size = q.shape[0]
        seq_len_q = q.shape[1]
        seq_len_k = k.shape[1]
        seq_len_v = v.shape[1]

        # Linear transformations and reshape to multi-head
        Q_heads = self.Q(q).view(batch_size, seq_len_q, self.num_heads, self.head_dim)
        K_heads = self.K(k).view(batch_size, seq_len_k, self.num_heads, self.head_dim)
        V_heads = self.V(v).view(batch_size, seq_len_v, self.num_heads, self.head_dim)

        # Permute to (batch_size, num_heads, seq_len, head_dim)
        Q_heads = Q_heads.permute(0, 2, 1, 3)
        K_heads = K_heads.permute(0, 2, 1, 3)
        V_heads = V_heads.permute(0, 2, 1, 3)

        # Scaled dot-product attention
        attention_scores = torch.matmul(Q_heads, K_heads.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply mask BEFORE softmax (if provided)
        if mask is not None:
            # Handle different mask shapes
            if mask.dim() == 3:
                # (batch_size, 1, seq_len_q, seq_len_k) -> (batch_size, num_heads, seq_len_q, seq_len_k)
                mask = mask.unsqueeze(1)
            # Mask out positions by setting attention scores to large negative value
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Apply attention weights
        output = torch.matmul(attention_weights, V_heads)
        output = output.permute(0, 2, 1, 3)
        output = output.reshape(batch_size, seq_len_q, self.d_model)

        return self.linear(output)


if __name__ == "__main__":
    # Example usage
    x = torch.randn(1, 10, 512)
    multi_head_attention = MultiHeadAttention(512, 8)
    # Self-attention: q, k, v are all the same
    print(multi_head_attention(x, x, x))

