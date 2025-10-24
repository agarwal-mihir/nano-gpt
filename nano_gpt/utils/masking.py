"""Masking utilities for attention"""

import torch


def generate_causal_mask(seq_len):
    """
    Generate causal mask for decoder self-attention.
    mask[i, j] = 1 if i >= j (can attend), 0 if i < j (cannot attend)

    Args:
        seq_len: Sequence length

    Returns:
        mask: (1, 1, seq_len, seq_len) causal mask
    """
    mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
    return mask


def generate_padding_mask(seq, pad_token_id=0):
    """
    Generate padding mask from input sequence.
    mask[i, j] = 1 if seq[i, j] != pad_token_id (can attend), 0 otherwise

    Args:
        seq: (batch_size, seq_len) input sequence
        pad_token_id: Padding token id (default: 0)

    Returns:
        mask: (batch_size, 1, seq_len) padding mask for key padding
    """
    mask = (seq != pad_token_id).unsqueeze(1)  # (batch_size, 1, seq_len)
    return mask

