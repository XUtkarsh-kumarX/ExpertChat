from datasets import load_dataset
import os

print("Connecting to Hugging Face Cloud...")
# Download the Databricks Dolly 15k high-quality instruction dataset
dataset = load_dataset("databricks/databricks-dolly-15k", split="train")

# Keywords to filter for Computer Science, Math, and Engineering
cs_keywords = ["algorithm", "computer", "software", "network", "database", 
               "memory", "CPU", "programming", "system", "data", "hardware"]

print("Filtering for Computer Science and Engineering topics...")
cs_data = []

for row in dataset:
    # Only keep the row if it matches our technical keywords
    text_corpus = (row['instruction'] + " " + row['response']).lower()
    if any(keyword in text_corpus for keyword in cs_keywords):
        cs_data.append(row)

print(f"Extracted {len(cs_data)} highly technical Q&A pairs instantly!")

os.makedirs("data", exist_ok=True)
print("Writing to data/cs_structured_dataset.txt...")

with open("data/cs_structured_dataset.txt", "w", encoding="utf-8") as f:
    for row in cs_data:
        question = row['instruction']
        # If there is context provided, merge it into the question
        if row.get('context'):
            question += f"\nContext: {row['context']}"
            
        answer = row['response']
        
        # Write the exact structure our model needs to learn
        f.write(f"Question: {question}\nAnswer: {answer}\n<|endoftext|>\n")

print("Done! You just bypassed 30 hours of local data generation in 10 seconds.")