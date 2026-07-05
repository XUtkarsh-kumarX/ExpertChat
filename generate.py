import torch
import torch.nn.functional as F
import re
from tokenizers import Tokenizer
from model import GPT

# 1. Setup Configuration & Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
tokenizer_path = "data/tokenizer.json"
model_weights_path = "custom_llm_41M.pt" 

print(f"Loading Inference Engine on device: {device.upper()}")

# 2. Load Tokenizer and Model
tokenizer = Tokenizer.from_file(tokenizer_path)
model = GPT(vocab_size=16000, d_model=512, num_layers=8, num_heads=8, max_length=256)
model.load_state_dict(torch.load(model_weights_path, map_location=device))
model.to(device)
model.eval()

# 3. Clean-up Function for Word-Level Tokenizer Output
def clean_llm_text(text):
    # Remove spaces before common punctuation marks (. , ! ? : ;)
    text = re.sub(r"\s+([.,!?::;])", r"\1", text)
    
    # Fix contractions and possessives (don ' t -> don't, I ' m -> I'm, dog ' s -> dog's)
    text = re.sub(r"\s*'\s*([a-zA-Z])", r"'\1", text)
    
    # Clean up spacing around quotation marks
    text = re.sub(r'\s*"\s*([^"]*?)\s*"\s*', r' "\1" ', text)
    
    # Remove duplicate spaces caused by the clean-up rules
    text = re.sub(r"\s+", " ", text)
    
    return text.strip()

# 4. Generation Loop
def generate_story(prompt, max_new_tokens=150, temperature=0.7, top_k=50):
    encoded = tokenizer.encode(prompt)
    x = torch.tensor([encoded.ids], dtype=torch.long, device=device)
    
    print(f"\nPrompt: {prompt}")
    print("Generating story... Please wait...")
    
    for _ in range(max_new_tokens):
        x_cond = x[:, -256:]
        
        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                logits, _ = model(x_cond)
        
        logits = logits[:, -1, :] / temperature
        
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')
        
        probs = F.softmax(logits, dim=-1)
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        
        x = torch.cat((x, next_token), dim=1)
        
        if next_token.item() == tokenizer.token_to_id("<|endoftext|>"):
            break
            
    # Decode the entire generated sequence of token IDs at once
    raw_story = tokenizer.decode(x[0].tolist())
    
    # Pass the raw text through our smart cleaner
    beautiful_story = clean_llm_text(raw_story)
    
    print("\n--- Generated Output ---")
    print(beautiful_story)
    print("------------------------")

if __name__ == "__main__":
    test_prompt = "Once upon a time, there was a field of grass. The grass was"
    generate_story(test_prompt, max_new_tokens=3, temperature=0.6, top_k=40)