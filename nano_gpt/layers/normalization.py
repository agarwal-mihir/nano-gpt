"""Normalization layers"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """
    Layer normalization.
    
    Args:
        d_model: Model dimension
        eps: Small constant for numerical stability
    """
    
    def __init__(self, d_model, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.d_model = d_model
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        """
        Apply layer normalization.
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            
        Returns:
            normalized: Normalized tensor (batch_size, seq_len, d_model)
        """
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True)
        return self.gamma * (x - mean) / torch.sqrt(variance + self.eps) + self.beta


if __name__ == "__main__":
    # Example usage
    x = torch.randn(1, 10, 512)
    layer_norm = LayerNorm(512)
    print(layer_norm(x).shape)

