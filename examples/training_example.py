"""Training example for Nano-GPT"""

import torch
import torch.nn as nn
import torch.optim as optim
from nano_gpt import TransformerModel


def main():
    print("=== Nano-GPT Training Example ===\n")
    
    # Model parameters
    src_vocab_size = 1000
    tgt_vocab_size = 1000
    d_model = 256
    num_heads = 8
    hidden_dim = 1024
    num_layers = 3
    max_len = 100
    dropout = 0.1
    
    # Create model
    print("1. Creating model...")
    model = TransformerModel(
        src_vocab_size, tgt_vocab_size, d_model,
        num_heads, hidden_dim, num_layers, max_len, dropout
    )
    
    # Define loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding token
    optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)
    
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   Optimizer: Adam (lr=0.0001)\n")
    
    # Dummy training data
    print("2. Preparing dummy training data...")
    num_batches = 5
    batch_size = 4
    src_seq_len = 10
    tgt_seq_len = 8
    
    # Training loop
    print("3. Training for 5 batches...\n")
    model.train()
    
    for batch_idx in range(num_batches):
        # Generate random batch
        src = torch.randint(1, src_vocab_size, (batch_size, src_seq_len))
        tgt = torch.randint(1, tgt_vocab_size, (batch_size, tgt_seq_len))
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass (teacher forcing: use all but last token as input)
        output = model(src, tgt[:, :-1])
        
        # Compute loss
        loss = criterion(
            output.reshape(-1, tgt_vocab_size),
            tgt[:, 1:].reshape(-1)
        )
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping (optional but recommended)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Update parameters
        optimizer.step()
        
        print(f"   Batch {batch_idx + 1}/5 - Loss: {loss.item():.4f}")
    
    print("\n=== Training Complete ===")


if __name__ == "__main__":
    main()

