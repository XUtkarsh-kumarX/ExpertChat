import os
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# 1. Create a data directory
os.makedirs("data", exist_ok=True)

print("Loading TinyStories dataset...")
# We use streaming=True to avoid downloading the entire massive dataset into RAM at once
dataset = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

# Take a subset of 50,000 stories for our local laptop training run
num_stories = 50000
iterator = iter(dataset)
stories = [next(iterator)["text"] for _ in range(num_stories)]

# Save raw text temporarily to train the tokenizer
raw_text_path = "data/tokenizer_train.txt"
with open(raw_text_path, "w", encoding="utf-8") as f:
    for story in stories:
        f.write(story + "\n<|endoftext|>\n")

print("Training custom BPE Tokenizer (Vocab Size: 16,000)...")
# Initialize an empty BPE model
tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
tokenizer.pre_tokenizer = Whitespace()

# Configure the trainer with your exact vocabulary size constraint
trainer = BpeTrainer(
    vocab_size=16000, 
    special_tokens=["<|endoftext|>", "<|unk|>", "<|pad|>"]
)

# Run the training process on your text file
tokenizer.train([raw_text_path], trainer)

# Save the tokenizer so you never have to retrain it
tokenizer.save("data/tokenizer.json")
print("Tokenizer trained and saved successfully to data/tokenizer.json!")