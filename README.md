🧠 Project Architecture & Evolution
This project was built in two distinct phases, showcasing both from-scratch model training and modern RAG integration.

Phase 1: From-Scratch Local LLM Training (The 41M Model)
Before relying on pre-trained weights, I wanted to understand the underlying mathematics and engineering of Large Language Models.

The Model: I built and trained a custom 41-Million parameter transformer model entirely from scratch.

The Data: Trained locally on my own computer using the TinyStories dataset.

The Goal: To build a foundational understanding of tokenization, self-attention mechanisms, and the rigorous hardware demands of local ML training.

The Outcome: The model successfully learned syntax and basic reasoning! However, I realized a 41M parameter ceiling was too low to grasp and explain highly technical Computer Science subjects for the final Android application.

Phase 2: The Qwen Upgrade & RAG Pipeline
To make the chatbot a true "CS Expert," I pivoted the architecture to a Retrieval-Augmented Generation (RAG) system.

The Engine: Swapped the custom 41M model for the highly efficient Qwen 1.7B parameter model, running locally via Ollama.

The Knowledge Base: I processed gigabytes of major Computer Science textbooks (PDFs), chunked them, and embedded them into a ChromaDB Vector Database.

The Result: Instead of hallucinating, the LLM now searches the vector database, reads the actual textbook chunks, and returns an answer citing the exact book name and page number.



# CS Expert Qwen: Local RAG Chatbot

An intelligent, Retrieval-Augmented Generation (RAG) based Android application designed to act as a rigorous Computer Science tutor.

## 📖 The Journey: From TinyStories to Qwen

This project originally started as an ambitious experiment: I trained my own custom 41-Million parameter Large Language Model on my local computer using the TinyStories dataset. The goal was to build a local CS Expert Chatbot Android app.

However, I quickly realized that a 41M parameter model was not powerful enough to understand and explain complex Computer Science concepts accurately.

**The Pivot:** Instead of relying on a weak foundation, I upgraded the AI engine. I integrated the Qwen model (specifically `qwen3:1.7b`) and built a custom RAG pipeline. By converting PDF textbooks of major CS subjects into a vector database, the bot now successfully answers highly technical questions by reading directly from the books!

## ✨ Features

 **Accurate, Sourced Answers:** The AI generates answers strictly based on the provided textbook context.


  **Exact Citations:** Every answer returns the exact book name and page number so users can verify and read the source material themselves.


  **Rich Text UI:** The React Native Android app supports Markdown formatting and syntax highlighting (using `react-syntax-highlighter`) for code blocks.


 **Persistent Memory:** Chat history is saved locally on the device using `AsyncStorage`.


 **Mobile-Ready:** Hosted backend server (via Firebase) allows the Android app to be used seamlessly on a physical phone.

---

## 🛠️ Tech Stack

### Frontend (Android App)

 **Framework:** React Native


 **State Management:** React Hooks (`useState`, `useEffect`)


**Storage:** `@react-native-async-storage/async-storage`

**UI Components:** `react-native-markdown-display`


### Backend (RAG Pipeline & API)

**Server:** FastAPI (Python)


**Vector Database:** ChromaDB (Persistent storage at `./vector_db`)


**LLM Engine:** Ollama running `qwen3:1.7b`

**Integration:** `requests` module to bridge FastAPI and the local Ollama instance.



---

## 🚀 How It Works (The Pipeline)

1. **User Query:** The user asks a CS-related question in the Android app, which is sent via a POST request to the FastAPI backend.


2. **Vector Search:** The FastAPI server connects to a ChromaDB collection (`academic_library`) containing embedded CS textbooks and retrieves the two most relevant document chunks.


3. **Prompt Engineering:** The retrieved text is injected into a strict prompt, instructing the LLM to act as a tutor and answer *only* using the provided context.


4. **Generation:** Ollama processes the prompt using the Qwen model and streams the text back to the server.


5. **Data Formatting & Delivery:** The server cleans the text grammar, bundles it with the source metadata (Book Name and Page Number), and returns it to the frontend.


6. **Display:** The React Native app renders the AI's response, formatting any code blocks with an `atomDark` theme, and lists the exact sources at the bottom of the message.
