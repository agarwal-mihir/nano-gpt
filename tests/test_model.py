"""Unit tests for transformer model"""

import torch
from nano_gpt import TransformerModel


def test_model_creation():
    """Test model instantiation"""
    model = TransformerModel(1000, 1000, 128, 4, 512, 2, 100, 0.1)
    assert model is not None
    print("✓ Model creation test passed")


def test_forward_pass():
    """Test forward pass"""
    model = TransformerModel(1000, 1000, 128, 4, 512, 2, 100, 0.1)
    src = torch.randint(0, 1000, (2, 10))
    tgt = torch.randint(0, 1000, (2, 8))
    
    output = model(src, tgt)
    
    assert output.shape == (2, 8, 1000)
    print("✓ Forward pass test passed")


def test_variable_lengths():
    """Test with variable sequence lengths"""
    model = TransformerModel(1000, 1000, 128, 4, 512, 2, 100, 0.1)
    
    test_cases = [
        ((1, 5), (1, 3)),
        ((4, 10), (4, 10)),
        ((2, 20), (2, 15))
    ]
    
    for src_shape, tgt_shape in test_cases:
        src = torch.randint(0, 1000, src_shape)
        tgt = torch.randint(0, 1000, tgt_shape)
        output = model(src, tgt)
        expected_shape = (tgt_shape[0], tgt_shape[1], 1000)
        assert output.shape == expected_shape
    
    print("✓ Variable length test passed")


def test_gradients():
    """Test gradient computation"""
    model = TransformerModel(1000, 1000, 128, 4, 512, 2, 100, 0.1)
    src = torch.randint(0, 1000, (2, 5))
    tgt = torch.randint(0, 1000, (2, 4))
    
    output = model(src, tgt)
    loss = output.sum()
    loss.backward()
    
    # Check that all parameters have gradients
    for param in model.parameters():
        assert param.grad is not None
    
    print("✓ Gradient computation test passed")


def test_eval_mode():
    """Test evaluation mode (no dropout)"""
    model = TransformerModel(1000, 1000, 128, 4, 512, 2, 100, 0.1)
    model.eval()
    
    src = torch.randint(0, 1000, (2, 5))
    tgt = torch.randint(0, 1000, (2, 4))
    
    with torch.no_grad():
        output1 = model(src, tgt)
        output2 = model(src, tgt)
    
    # In eval mode with no dropout, outputs should be identical
    assert torch.allclose(output1, output2)
    print("✓ Evaluation mode test passed")


def run_all_tests():
    """Run all tests"""
    print("=== Running Model Tests ===\n")
    
    test_model_creation()
    test_forward_pass()
    test_variable_lengths()
    test_gradients()
    test_eval_mode()
    
    print("\n=== All Tests Passed ===")


if __name__ == "__main__":
    run_all_tests()

