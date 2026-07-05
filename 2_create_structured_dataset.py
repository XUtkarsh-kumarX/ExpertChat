import os
import fitz  # PyMuPDF
import easyocr
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Initialize OCR fallback engine
print("Initializing OCR Engine (CPU Mode)...")
reader = easyocr.Reader(['en'], gpu=False)

def extract_clean_text(pdf_path):
    doc = fitz.open(pdf_path)
    full_text = []
    print(f"\nParsing pages from: {pdf_path}")
    
    # Process pages 20 to 50 to skip front-matter/indexes and target real chapters
    start_page = min(20, len(doc) - 1)
    end_page = min(50, len(doc))
    
    for page_num in range(start_page, end_page):
        page = doc[page_num]
        text = page.get_text()
        
        # Trigger OCR if page contains no selectable text bytes
        if len(text.strip()) < 50:
            print(f" -> Page {page_num+1}: Scanned page layout detected. Running OCR...")
            pix = page.get_pixmap(dpi=150)
            img_bytes = pix.tobytes("png")
            ocr_result = reader.readtext(img_bytes, detail=0)
            text = " ".join(ocr_result)
            
        full_text.append(text)
    return "\n".join(full_text)

def generate_multi_format_data(book_name, domain, context_chunk):
    url = "http://localhost:11434/api/generate"
    
    system_prompt = f"""You are an elite Computer Science professor. Your task is to transform the following raw textbook excerpt into highly structured instructional data for training a new LLM.
You MUST output exactly three distinct blocks based on the text, separated by your end of text token <|endoftext|>.
Vary the formats exactly as requested below:

Format 1 (Q&A):
Question: [Direct, precise technical question]
Answer: [Dense, authoritative answer using exact textbook concepts]

Format 2 (Topic Block):
Topic: [Specific algorithmic or system mechanism name]
Definition: [Rigorous, bookish definition of that topic]

Format 3 (Hierarchical Breadcrumb):
CS > {domain} > [Sub-topic Layer]
Concept Summary: [A high-level synthesis block explaining the mechanism]

Do not include any chat formatting, introductory text, or markdown code blocks. Output the raw structural rows directly."""

    payload = {
        "model": "llama3",
        "prompt": f"{system_prompt}\n\nText Excerpt from {book_name}:\n{context_chunk}",
        "stream": False
    }
    
    try:
        response = requests.post(url, json=payload)
        return response.json().get("response", "")
    except Exception as e:
        print(f"Ollama Connection Error: {e}")
        return ""

if __name__ == "__main__":
    # Crucial: These filenames now exactly match your uploaded documents on disk!
    target_library = [
        {
            "file": "Advanced.Programming.in.the.UNIX.Environment.3rd.Edition.0321637739.pdf", 
            "domain": "Systems Programming"
        },
        {
            "file": "Martin-Kleppmann---Designing-Data-Intensive-Applications_-O’Reilly-Media-(2017).pdf", 
            "domain": "Distributed Storage"
        },
        {
            "file": "Object Orinted Programming With C++ by E Balagurusamy - 5ed (2011).pdf", 
            "domain": "Object Oriented Design"
        }
    ]
    
    os.makedirs("data", exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    
    with open("data/cs_structured_dataset.txt", "w", encoding="utf-8") as out_file:
        for book in target_library:
            if not os.path.exists(book["file"]):
                print(f"Skipping {book['file']} - File was not found in the root folder.")
                continue
                
            raw_text = extract_clean_text(book["file"])
            chunks = splitter.split_text(raw_text)
            
            print(f"Generating structured blocks via Ollama for {book['file']}...")
            # Run across the first 5 dense segments per book for a high-quality test batch
            for i, chunk in enumerate(chunks[:5]):
                print(f" -> Submitting block {i+1}/5 to CPU-Ollama...")
                formatted_output = generate_multi_format_data(book["file"], book["domain"], chunk)
                if formatted_output.strip():
                    out_file.write(formatted_output + "\n<|endoftext|>\n")
                    
    print("\nSuccess! Phase 2 dataset is now populated at: data/cs_structured_dataset.txt")