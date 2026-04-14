# AI-Powered Document QA System (RAG)

A production-ready Retrieval-Augmented Generation (RAG) system built with FastAPI, FAISS, and OpenAI. This system allows you to upload PDF documents and ask questions grounded in the extracted content.

## 🚀 Features
- **PDF Ingestion**: Automatic text extraction and metadata parsing.
- **Smart Chunking**: Overlapping character-based splitting to preserve context.
- **Semantic Search**: FAISS-powered vector storage for millisecond-speed retrieval.
- **LLM Grounding**: Prompt engineering to prevent hallucinations.
- **Production Logging**: Centralized logging and global exception handling.
- **FastAPI Backend**: Fully typed schemas and automatic Swagger UI.

## 🛠️ Tech Stack
- **Language**: Python 3.10+
- **Retrieval**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: Sentence-Transformers (`all-MiniLM-L6-v2`)
- **LLM**: OpenAI GPT-3.5 Turbo
- **Web Framework**: FastAPI + Uvicorn

## 📂 Project Structure
```text
ai-rag/
├── api/                # FastAPI routes and schemas
├── ingestion/          # PDF parsing & chunking logic
├── embeddings/         # Vector embedding wrapper
├── vectorstore/        # FAISS index management
├── llm/                # Prompt building & LLM generation
├── uploads/            # Temporary storage for PDFs
├── config.py           # Centralized configuration
├── pipeline.py         # End-to-end RAG workflow
└── main.py             # API Entry point
```

## ⚙️ Setup & Installation

1. **Clone & Navigate**
   ```bash
   cd ai-rag
   ```

2. **Environment Setup**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configuration**
   Create a `.env` file in the root directory:
   ```env
   OPENAI_API_KEY=your_key_here
   ```

4. **Run the Server**
   ```bash
   uvicorn main:app --reload
   ```

## 🔍 API Usage

### 1. Health & Status
`GET /api/v1/health`
Check if the system is alive and how many document chunks are indexed.

### 2. Ingest a Document
`POST /api/v1/ingest` (Multipart/Form-Data)
Upload a PDF to the system.
```bash
curl -X POST http://localhost:8000/api/v1/ingest -F "file=@example.pdf"
```

### 3. Query the System
`POST /api/v1/query` (JSON)
Ask a question based on your uploaded documents.
```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How does RAG work?", "top_k": 5}'
```

## 🧠 Advanced Optimizations (Production)
- **Reranking**: Integrated a Cross-Encoder step to improve retrieval precision.
- **Lazy Loading**: LLM models and heavy libraries are loaded only when needed to save memory.
- **Centralized Logging**: Standardized log formats for tracing and debugging.

## 🛡️ License
MIT
