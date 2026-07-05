import re
import chromadb
import requests

print("Using Ollama + Qwen 1.7B")
print("Connecting to Textbook Vector Database...")

chroma_client = chromadb.PersistentClient(
    path="./vector_db"
)

collection = chroma_client.get_collection(
    name="academic_library"
)

print("Database loaded successfully.")

# --- 4. SAFE Output Formatting (No Markdown Destruction) ---
def clean_llm_text(text):
    """
    Cleans grammatical spacing without collapsing newlines or destroying code indentations.
    Important: Do NOT collapse multiple spaces or newlines using r"\s+" -> " " 
    because it breaks LaTeX block equations ($$) and programming code block indentations.
    """
    if not text:
        return ""
    # Clean up double punctuation spaces but preserve newlines
    text = re.sub(r"[ \t]+([.,!?::;])", r"\1", text)
    text = re.sub(r"[ \t]*'[ \t]*([a-zA-Z])", r"'\1", text)
    return text.strip()

# --- 5. AUTOMATIC LATEX & CODE PREPROCESSOR (Fallback) ---
def auto_format_formulas_and_code(text):
    """
    A safety fallback. If the 1.7B model outputs raw LaTeX expressions 
    or code blocks but forgets to put delimiters, this regex wraps them.
    """
    if not text:
        return ""

    # 1. Look for obvious unwrapped LaTeX elements (e.g. \frac, \sqrt, \int, \sum)
    # and wrap them inside inline '$ ... $'
    latex_keywords = [
        r"\\frac\{[^{}]*\}\{[^{}]*\}", # \frac{a}{b}
        r"\\sqrt\{[^{}]*\}",          # \sqrt{x}
        r"\\sum_[^{}]*\^[^{} ]*",     # \sum_a^b
        r"\\int_[^{}]*\^[^{} ]*",     # \int_a^b
        r"\\[alpha|beta|gamma|theta|pi|sigma|mu|lambda|delta|infty|times|partial|nabla]+"
    ]
    
    for pattern in latex_keywords:
        # Regex to match if it's NOT already wrapped in dollars
        unwrapped_pattern = re.compile(rf"(?<!\$)( {pattern} )(?!\$)")
        text = unwrapped_pattern.sub(r" $\1$ ", text)

    # 2. Convert common plain text equations into inline math (e.g. x^2, a_i, E = mc^2)
    # Match strings containing standard assignments and powers but not plain text words
    math_pattern = re.compile(r"(?<!\$)\b([a-zA-Z0-9_+\-*\/=\s()]{1,15}[\^|_][a-zA-Z0-9_{}]+|[a-zA-Z0-9_+\-*\/=\s()]{1,15}=[a-zA-Z0-9_+\-*\/=\s()]{1,15})\b(?!\$)")
    
    def math_replacer(match):
        item = match.group(1).strip()
        # Avoid matching single words or simple plain sentences
        if any(char in item for char in ["=", "^", "_", "+", "-", "*", "/"]):
            return f" ${item}$ "
        return match.group(0)

    text = math_pattern.sub(math_replacer, text)
    
    # Clean up any triple/quadruple dollar symbol conflicts
    text = text.replace("$$$", "$$")
    return text

# --- 6. Generation Function ---
def generate_text(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen3:1.7b",  # Adjusted to match your exact run version
            "prompt": prompt,
            "stream": False,
            "options": {
                 "temperature": 0.1,  # Lower temperature makes model strictly follow formatting directives
                 "num_predict": 600,
                 "num_ctx": 8192
            }
        }
    )
    return response.json()["response"].strip()

# --- 7. The RAG Pipeline ---
def ask_the_expert(user_query):
    print(f"\n[User Query]: {user_query}")
    print("Searching library for evidence...")
    
    # Step A: Search the Vector Database for the top 2 most relevant chunks
    results = collection.query(
        query_texts=[user_query],
        n_results=2
    )
    
    retrieved_docs = results['documents'][0]
    metadata_list = results['metadatas'][0]
    
    if not retrieved_docs:
        print("No textbook data found for this query.")
        return

    # Combine the retrieved textbook paragraphs into one context block
    context_block = "\n\n".join(retrieved_docs)
    
    # Step B: Strict Prompt instructing the model to format math formulas and code explicitly!
    rag_prompt = f"""You are an expert Computer Science and Mathematics tutor.

INSTRUCTIONS ON OUTPUT FORMATTING (CRITICAL):
1. Write ALL programming code blocks inside markdown code blocks, specifying the language. For example:
```kotlin
val count = 10
```
2. Write ALL mathematical equations, formulas, variables, and expressions using standard LaTeX notation:
   - For multi-line equations or block math equations, wrap them in double dollar signs on their own lines. Example:
     $$\\sum_{{i=1}}^{{n}} i = \\frac{{n(n+1)}}{{2}}$$
   - For inline variables, short equations, or terms inside a sentence, wrap them in single dollar signs. Example: $E=mc^2$ or $y = mx + b$.
3. If the context contains plain formulas without '$' or '$$', you MUST translate them into valid LaTeX math markup wrapped with '$' or '$$'.

Use ONLY the provided textbook context below to answer. If the context does not contain the answer, say "I cannot find the answer in the provided textbook context."

TEXTBOOK CONTEXT:
{context_block}

QUESTION:
{user_query}

ANSWER:
"""
    
    print("Synthesizing answer using Qwen...\n")
    
    # Step C: Generate the answer
    raw_answer = generate_text(rag_prompt)
    
    # Step D: Post-process the answer (Apply fallback auto-formatting and safe grammatical cleaning)
    formatted_answer = auto_format_formulas_and_code(raw_answer)
    final_answer = clean_llm_text(formatted_answer)
    
    # Step E: Print the result with academic citations!
    print("==================================================")
    print(" AI TUTOR RESPONSE:")
    print("==================================================")
    print(final_answer)
    print("\n SOURCES CITED:")
    for i, meta in enumerate(metadata_list):
        print(f" - {meta['book']} (Page {meta['page']})")
    print("==================================================")

# --- 8. Interactive Terminal Execution ---
if __name__ == "__main__":
    print("\n" + "="*50)
    print("   SYSTEM READY: LOCAL CS EXPERT ONLINE")
    print(" Type 'exit' or 'quit' to shut down the engine.")
    print("="*50 + "\n")
    
    while True:
        try:
            user_question = input("\n[You]: ")
            if user_question.lower() in ['exit', 'quit']:
                print("Shutting down the AI engine. Goodbye!")
                break
            if not user_question.strip():
                continue
                
            ask_the_expert(user_question)
            
        except KeyboardInterrupt:
            print("\nShutting down the AI engine. Goodbye!")
            break