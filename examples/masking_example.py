"""Example demonstrating custom masking"""

import torch
from nano_gpt import TransformerModel, generate_causal_mask, generate_padding_mask


def main():
    print("=== Masking Example ===\n")
    
    # Create model
    model = TransformerModel(1000, 1000, 128, 4, 512, 2, 100, 0.1)
    
    # Example 1: Causal mask
    print("1. Causal Mask (for autoregressive generation):")
    seq_len = 5
    causal_mask = generate_causal_mask(seq_len)
    print(f"   Shape: {causal_mask.shape}")
    print("   Mask (1=attend, 0=ignore):")
    print(causal_mask.squeeze())
    print("   → Each position can only attend to current and previous positions\n")
    
    # Example 2: Padding mask
    print("2. Padding Mask (for variable-length sequences):")
    sequences = torch.tensor([
        [1, 2, 3, 4, 0],  # One padding token
        [5, 6, 0, 0, 0],  # Three padding tokens
    ])
    padding_mask = generate_padding_mask(sequences, pad_token_id=0)
    print(f"   Sequences:\n{sequences}")
    print(f"   Mask shape: {padding_mask.shape}")
    print(f"   Mask (True=attend, False=ignore):\n{padding_mask.squeeze()}")
    print("   → Padding tokens (0) are masked out\n")
    
    # Example 3: Using masks in the model
    print("3. Using custom masks in forward pass:")
    src = torch.randint(1, 1000, (2, 8))  # No padding tokens
    tgt = torch.randint(1, 1000, (2, 6))
    
    # Create custom masks
    src_mask = generate_padding_mask(src, pad_token_id=0)
    tgt_mask = generate_causal_mask(6)
    
    model.eval()
    with torch.no_grad():
        output = model(src, tgt, src_mask=src_mask, tgt_mask=tgt_mask)
    
    print(f"   Output shape: {output.shape}")
    print("   ✓ Custom masks applied successfully\n")
    
    # Example 4: Automatic mask generation
    print("4. Automatic mask generation (default behavior):")
    with torch.no_grad():
        output_auto = model(src, tgt)  # Masks generated automatically
    
    print(f"   Output shape: {output_auto.shape}")
    print("   ✓ Model automatically generates appropriate masks\n")
    
    print("=== Masking Example Complete ===")


if __name__ == "__main__":
    main()

