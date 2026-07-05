import re
import chromadb
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# --- 1. FastAPI Setup ---
app = FastAPI(title="Local CS Expert API")

# --- 2. Database Initialization (Runs once when server starts) ---
print("Initializing API Server...")
print("Using Ollama + Qwen3 1.7B")
print("Connecting to Textbook Vector Database...")

chroma_client = chromadb.PersistentClient(
    path="./vector_db"
)

collection = chroma_client.get_collection(
    name="academic_library"
)

print("Database loaded successfully. Waiting for requests...")

# --- 3. Data Models ---
# This defines the exact JSON structure the Android app will send
class ChatRequest(BaseModel):
    question: str

# --- 4. Output Formatting (Clean Grammar) ---
def clean_llm_text(text):
    text = re.sub(r"\s+([.,!?::;])", r"\1", text)
    text = re.sub(r"\s*'\s*([a-zA-Z])", r"'\1", text)
    text = re.sub(r'\s*"\s*([^"]*?)\s*"\s*', r' "\1" ', text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# --- 5. Generation Function ---
def generate_text(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen3:1.7b",
            "prompt": prompt,
            "stream": False,
            "options": {
                 "temperature": 0.3,
                 "num_predict": 500,
                 "num_ctx": 8192
            }
        }
    )
    return response.json()["response"].strip()

# --- 6. The RAG Pipeline (Refactored to Return Data) ---
def ask_the_expert(user_query):
    print(f"\n[Processing Incoming Query]: {user_query}")
    
    # Step A: Search the Vector Database
    results = collection.query(
        query_texts=[user_query],
        n_results=2
    )
    
    retrieved_docs = results['documents'][0]
    metadata_list = results['metadatas'][0]
    
    if not retrieved_docs:
        # Return a structured error response instead of just printing
        return {
            "answer": "No textbook data found for this query.",
            "sources": []
        }

    # Step B: Build the strict prompt
    context_block = " ".join(retrieved_docs)
    rag_prompt = f"""
You are an expert computer science tutor.

Use ONLY the provided textbook context when answering.

If the answer cannot be found in the context,
say so clearly.

TEXTBOOK CONTEXT:
{context_block}

QUESTION:
{user_query}

ANSWER:
"""
    
    # Step C: Generate the answer
    final_answer = generate_text(rag_prompt)
    cleaned_answer = clean_llm_text(final_answer)
    
    # Step D: Package the response and sources into a dictionary
    sources = []
    for meta in metadata_list:
        sources.append({
            "book": meta.get('book', 'Unknown Book'), 
            "page": meta.get('page', 'Unknown Page')
        })
        
    return {
        "answer": cleaned_answer,
        "sources": sources
    }

# --- 7. The API Endpoint ---
@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        # Pass the incoming question to your RAG pipeline
        response_data = ask_the_expert(request.question)
        
        # Send the JSON back to the Android App
        return response_data
        
    except Exception as e:
        # If something crashes, tell the app there was a server error
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal Server Error")