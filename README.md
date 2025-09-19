# 📖 Foundational RAG System - "Chat with The Art of War"

> A foundational RAG (Retrieval-Augmented Generation) application built to master the core principles of the RAG architecture. This project allows a user to have a conversation with the complete text of "The Art of War" by Sun Tzu.

## About The Project

This project was my first deep dive into building an end-to-end RAG system. The primary goal was to understand and implement the full data pipeline: ingesting a private document, processing it into a searchable vector store, and building a web application to interact with it.

This project served as the foundation for my more advanced "Smart Travel Assistant" and was where I solved numerous real-world engineering challenges related to library dependencies and data corruption.

## Key Features

-   **Document Ingestion:** Loads, chunks, and embeds a full text document into a persistent FAISS vector store.
-   **Core RAG Pipeline:** Implements the fundamental retrieve-and-generate pattern to answer questions based solely on the source text.
-   **Conversational Interface:** A simple Flask web application allows users to interact with the knowledge base.
-   **Hallucination Prevention:** Uses a carefully engineered system prompt to ensure the LLM is strictly grounded in the provided document.

## Tech Stack

-   **AI Framework:** LangChain
-   **Vector Store:** FAISS
-   **Web Framework:** Flask
-   **LLM & API:** Groq (Llama3)
-   **Core Libraries:** Python, `sentence-transformers`, `pypdf` (initially), `python-dotenv`

## Getting Started

1.  **Clone the repo:** `git clone https://github.com/dineshgopim/foundational_rag_project.git`
2.  **Install dependencies:** `pip install -r requirements.txt`
3.  **Set up `.env` file:** Create a `.env` file with your `GROQ_API_KEY`.
4.  **Build the index:** `python load_text.py`
5.  **Run the app:** `python app.py`