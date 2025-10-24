"""Basic usage example for Nano-GPT"""

import torch
from nano_gpt import TransformerModel


def main():
    print("=== Nano-GPT Basic Usage Example ===\n")
    
    # Create a transformer model
    print("1. Creating transformer model...")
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
    print(f"   Model created with {sum(p.numel() for p in model.parameters()):,} parameters\n")
    
    # Prepare sample input
    print("2. Preparing sample input...")
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 8
    
    src = torch.randint(0, 10000, (batch_size, src_seq_len))
    tgt = torch.randint(0, 10000, (batch_size, tgt_seq_len))
    print(f"   Source shape: {src.shape}")
    print(f"   Target shape: {tgt.shape}\n")
    
    # Forward pass
    print("3. Running forward pass...")
    model.eval()
    with torch.no_grad():
        output = model(src, tgt)
    print(f"   Output shape: {output.shape}")
    print(f"   Output logits range: [{output.min().item():.2f}, {output.max().item():.2f}]\n")
    
    # Get predictions
    print("4. Getting predictions...")
    probs = torch.softmax(output, dim=-1)
    predictions = torch.argmax(probs, dim=-1)
    print(f"   Predictions shape: {predictions.shape}")
    print(f"   Sample predictions: {predictions[0, :5].tolist()}\n")
    
    print("=== Example Complete ===")


if __name__ == "__main__":
    main()

