"""Unit tests for attention mechanism"""

import torch
from nano_gpt import MultiHeadAttention, generate_causal_mask, generate_padding_mask


def test_attention_creation():
    """Test attention module creation"""
    attn = MultiHeadAttention(d_model=128, num_heads=8)
    assert attn is not None
    assert attn.d_model == 128
    assert attn.num_heads == 8
    print("✓ Attention creation test passed")


def test_attention_forward():
    """Test attention forward pass"""
    attn = MultiHeadAttention(d_model=128, num_heads=8)
    x = torch.randn(2, 10, 128)
    
    output = attn(x, x, x)
    
    assert output.shape == x.shape
    print("✓ Attention forward test passed")


def test_causal_mask():
    """Test causal mask generation"""
    mask = generate_causal_mask(5)
    
    assert mask.shape == (1, 1, 5, 5)
    # Check it's lower triangular
    mask_2d = mask.squeeze()
    for i in range(5):
        for j in range(5):
            if j > i:
                assert mask_2d[i, j] == 0
            else:
                assert mask_2d[i, j] == 1
    
    print("✓ Causal mask test passed")


def test_padding_mask():
    """Test padding mask generation"""
    seq = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]])
    mask = generate_padding_mask(seq, pad_token_id=0)
    
    assert mask.shape == (2, 1, 5)
    # Check padding positions are False
    assert mask[0, 0, 3] == False
    assert mask[0, 0, 4] == False
    assert mask[1, 0, 2] == False
    
    print("✓ Padding mask test passed")


def test_attention_with_mask():
    """Test attention with masking"""
    attn = MultiHeadAttention(d_model=64, num_heads=4)
    x = torch.randn(2, 5, 64)
    
    # Test with causal mask
    causal_mask = generate_causal_mask(5)
    output_masked = attn(x, x, x, mask=causal_mask)
    output_no_mask = attn(x, x, x, mask=None)
    
    assert output_masked.shape == x.shape
    assert not torch.allclose(output_masked, output_no_mask)
    
    print("✓ Masked attention test passed")


def test_cross_attention():
    """Test cross-attention (Q from one source, K/V from another)"""
    attn = MultiHeadAttention(d_model=64, num_heads=4)
    q = torch.randn(2, 5, 64)
    kv = torch.randn(2, 8, 64)
    
    output = attn(q, kv, kv)
    
    assert output.shape == (2, 5, 64)  # Output length matches query length
    print("✓ Cross-attention test passed")


def run_all_tests():
    """Run all attention tests"""
    print("=== Running Attention Tests ===\n")
    
    test_attention_creation()
    test_attention_forward()
    test_causal_mask()
    test_padding_mask()
    test_attention_with_mask()
    test_cross_attention()
    
    print("\n=== All Tests Passed ===")


if __name__ == "__main__":
    run_all_tests()

