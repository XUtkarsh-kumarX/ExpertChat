import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# ... the rest of your imports stay the same
import torch
from torch.utils.data import DataLoader
from dataset import TinyStoriesDataset
from model import GPT # Assuming you named the architecture file model.py

# 1. Hyperparameters & Device Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 32
learning_rate = 5e-4 # 0.0005 is the sweet spot for small models
max_iters = 3000

print(f"Initializing training on: {device.upper()}")

# 2. Load Dataset and Model
print("Loading dataset...")
dataset = TinyStoriesDataset("data/cs_structured_dataset.txt", "data/tokenizer.json", max_length=256)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

print("Initializing 41.5M Parameter Model...")
model = GPT(vocab_size=16000, d_model=512, num_layers=8, num_heads=8, max_length=256)
model.load_state_dict(torch.load("custom_llm_41M.pt", map_location=device))
model.to(device)

# 3. Optimizer Setup (AdamW with weight decay for regularization)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)

# Enable Mixed Precision to fully utilize RTX 4050 Tensor Cores
scaler = torch.amp.GradScaler('cuda')

print("Starting Training Loop...")
model.train()
step = 0
epoch = 0

# Keep running epochs until we manually break at max_iters
while step < max_iters:
    print(f"\n--- Starting Epoch {epoch} ---")
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda'):
            logits, loss = model(x, targets=y)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        if step % 50 == 0:
            print(f"Step {step} | Loss: {loss.item():.4f}")

        # Save a backup every 5,000 steps
        if step > 0 and step % 5000 == 0:
            torch.save(model.state_dict(), f"checkpoint_step_{step}.pt")
            print(f"Saved backup: checkpoint_step_{step}.pt")    
        
        step += 1
        
        # This will now correctly trigger across multiple epochs
        if step >= max_iters:
            break
            
    epoch += 1 # Increment epoch counter when dataloader finishes a full cycle

print("Training Complete. Saving final weights...")
torch.save(model.state_dict(), "custom_llm_41M.pt")
print("Model saved as custom_llm_41M.pt!")