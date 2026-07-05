import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalMultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8, max_length=256):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be perfectly divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        # Combined projection layer for Query, Key, and Value matrices
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        
        # Output projection layer back into the residual pathway
        self.c_proj = nn.Linear(d_model, d_model)
        
        # Causal mask buffer registered so it automatically moves to the target device (CPU/GPU)
        self.register_buffer(
            "bias", 
            torch.tril(torch.ones(max_length, max_length)).view(1, 1, max_length, max_length)
        )

    def forward(self, x):
        B, T, C = x.size()
        
        # Project input to Q, K, V and split along the channel dimension
        q, k, v = self.c_attn(x).split(self.d_model, dim=2)
        
        # Reshape for multi-head processing
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention calculation
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        
        # Apply the causal mask to enforce autoregressive behavior
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        
        # Softmax normalization converts masked scores to clean probabilities
        att = F.softmax(att, dim=-1)
        
        # Multiply attention probabilities by the Value matrix
        y = att @ v
        
        # Re-assemble (concatenate) all attention heads back into original shape
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # Final linear output projection
        out = self.c_proj(y)
        
        return out

class FeedForward(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(), # The standard activation function for modern LLMs
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(0.1) # Prevents overfitting on our small dataset
        )

    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, num_heads=8, max_length=256):
        super().__init__()
        # LayerNorm stabilizes the learning process before each major transformation
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalMultiHeadAttention(d_model, num_heads, max_length)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model)

    def forward(self, x):
        # The '+' implements Residual Connections (skipping layers to preserve gradients)
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size=16000, d_model=512, num_layers=8, num_heads=8, max_length=256):
        super().__init__()
        self.max_length = max_length
        
        # 1. Embeddings: Turning integers into dense mathematical vectors
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_length, d_model) # Positional awareness
        
        # 2. The Core: Stacking 8 identical Transformer blocks
        self.blocks = nn.Sequential(
            *[TransformerBlock(d_model, num_heads, max_length) for _ in range(num_layers)]
        )
        
        # 3. The Output: Final normalization and projection back to vocabulary
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight Tying: A massive optimization that saves VRAM by sharing 
        # the embedding weights with the final output layer
        self.token_emb.weight = self.lm_head.weight

    def forward(self, idx, targets=None):
        B, T = idx.size()
        
        # Generate positional integers from 0 to T-1
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        
        # Add Token and Positional Embeddings together
        x = self.token_emb(idx) + self.pos_emb(pos)
        
        # Pass through the 8 layers
        x = self.blocks(x)
        x = self.ln_f(x)
        
        # Project to vocabulary size to get raw scores (logits)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # Flatten the batch and sequence dimensions to calculate Cross Entropy
            B, T, C = logits.size()
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss