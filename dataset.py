import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer

class TinyStoriesDataset(Dataset):
    def __init__(self, txt_file, tokenizer_path, max_length=256):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.max_length = max_length
        
        # Load and encode the entire raw text corpus into a single flat token stream
        with open(txt_file, 'r', encoding='utf-8') as f:
            raw_text = f.read()
        
        print("Tokenizing entire corpus...")
        encoded = self.tokenizer.encode(raw_text)
        self.tokens = encoded.ids
        print(f"Total tokens in training corpus: {len(self.tokens)}")

    def __len__(self):
        # The number of available chunks of size max_length
        return len(self.tokens) // self.max_length - 1

    def __getitem__(self, idx):
        # Extract the chunk sequence
        start_idx = idx * self.max_length
        end_idx = start_idx + self.max_length
        
        # Input tensor (x) and target tensor (y) shifted by 1 token
        chunk = self.tokens[start_idx : end_idx + 1]
        
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        
        return x, y