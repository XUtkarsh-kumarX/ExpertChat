import os
import fitz  # PyMuPDF
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Initialize persistent drive storage database
print("Initializing Local Vector Database...")
chroma_client = chromadb.PersistentClient(path="./vector_db")

# Chroma will handle generating embeddings locally on your CPU for free
collection = chroma_client.get_or_create_collection(name="academic_library")

def index_pdf_with_metadata(pdf_path, book_title, category):
    if not os.path.exists(pdf_path):
        print(f"Skipping: {pdf_path} (File not found in folder)")
        return
        
    doc = fitz.open(pdf_path)
    # We chunk the text into 700-character blocks with a 100-character overlap 
    # so we never accidentally cut a sentence or formula in half.
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    
    print(f"\nCommitting '{book_title}' to Vector Index...")
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        raw_page_text = page.get_text()
        
        # Skip raw cover images or blank spacer pages
        if len(raw_page_text.strip()) < 50:
            continue  
            
        # Segment individual page text into dense semantic pieces
        chunks = splitter.split_text(raw_page_text)
        
        for i, chunk_text in enumerate(chunks):
            chunk_id = f"{pdf_path}_page{page_num + 1}_chunk{i}"
            
            # Enforce your precise metadata mapping strategy
            metadata_payload = {
                "book": book_title,
                "page": int(page_num + 1), # Store exact physical page citation
                "category": category
            }
            
            # Save to the database
            collection.add(
                documents=[chunk_text],
                metadatas=[metadata_payload],
                ids=[chunk_id]
            )
            
    print(f"Successfully cataloged {book_title}!")

if __name__ == "__main__":
    print("--- Phase 3: Building External Memory ---")
    
    folder = "books/"
    
    # Automatically find EVERY .pdf file in the folder
    if not os.path.exists(folder):
        print(f"Error: The folder '{folder}' does not exist. Please create it and add your PDFs.")
    else:
        all_files = os.listdir(folder)
        pdf_files = [f for f in all_files if f.endswith('.pdf')]
        
        print(f"Found {len(pdf_files)} textbooks in the '{folder}' directory. Starting bulk indexing...\n")
        
        for filename in pdf_files:
            file_path = os.path.join(folder, filename)
            
            # Auto-generate a clean book title by removing the .pdf and replacing dots/dashes with spaces
            clean_title = filename.replace(".pdf", "").replace(".", " ").replace("-", " ").replace("_", " ")
            
            index_pdf_with_metadata(
                pdf_path=file_path,
                book_title=clean_title,
                category="Computer Science Core" # Generic category for all auto-detected books
            )
            
        print("\nMass Library Indexing Complete! Your 'vector_db' folder is fully populated.")