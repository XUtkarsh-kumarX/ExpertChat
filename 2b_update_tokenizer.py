from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import os

print("Updating BPE Tokenizer with Computer Science AND Basic English vocabulary...")

# Initialize our tokenizer configuration
tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
tokenizer.pre_tokenizer = Whitespace()

trainer = BpeTrainer(
    vocab_size=16000, 
    special_tokens=["<|endoftext|>", "<|unk|>", "<|pad|>"]
)

# THE CHANGE: We train on BOTH files to merge the vocabularies
files_to_train = [
    "data/tokenizer_train.txt",      # Your original Phase 1 English data
    "data/cs_structured_dataset.txt" # Your new Phase 2 Technical data
]

# Ensure both files exist before training
for f in files_to_train:
    if not os.path.exists(f):
        print(f"ERROR: Could not find {f}. Make sure you ran the data scripts!")
        exit()

print("Training tokenizer... this will take a few seconds.")
tokenizer.train(files_to_train, trainer)

# Save it to disk (overwriting the old story tokenizer)
tokenizer.save("data/tokenizer.json")
print("Tokenizer successfully optimized! Vocabulary locked at 16,000 tokens.")