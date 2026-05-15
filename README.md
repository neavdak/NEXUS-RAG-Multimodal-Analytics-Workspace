# NEXUS RAG — Multimodal Analytics Workspace

A full-stack intelligent document analysis platform. Upload PDFs, images, CSVs, and log files — then chat with your data using a **local LLM via Ollama**. No API key required.

---

## Project Structure

```
NEXUS-RAG/
├── index.html        ← Main app UI
├── style.css         ← All styles
├── app.js            ← Frontend logic (calls Ollama directly)
├── server.py         ← FastAPI RAG backend (FAISS + embeddings)
├── requirements.txt  ← Python dependencies
└── README.md
```

---

## Quick Start

### 1. Install Ollama & pull a model

```bash
# Download Ollama from https://ollama.com
ollama pull llama3        # or any model you prefer
ollama serve              # keep this running
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the backend

```bash
# Optionally pick a model (defaults to llama3:8b)
set OLLAMA_MODEL=llama3:8b      # Windows
export OLLAMA_MODEL=llama3:8b   # Linux/macOS

python server.py
# Backend runs at http://localhost:8000
```

### 4. Serve the frontend

```bash
python -m http.server 8080
# Open http://localhost:8080/index.html
```

---

## Backend API

| Method | Endpoint     | Description                              |
|--------|-------------|------------------------------------------|
| GET    | /health      | Server status + model info               |
| POST   | /ingest      | Upload a file (PDF/image/CSV/log/JSON)   |
| POST   | /query       | RAG query against ingested documents     |
| POST   | /report      | Generate full analytical report          |
| GET    | /docs-list   | List all ingested documents              |
| DELETE | /reset       | Clear the vector index                   |

---

## Architecture

```
User Upload
    │
    ▼
[Data Ingestion]          ← PyMuPDF, Pillow, Pandas, Tesseract
    │  Parse PDFs, OCR images, tokenize CSVs, chunk logs
    ▼
[Embedding Layer]         ← sentence-transformers (all-MiniLM-L6-v2)
    │  384-dim vectors, normalized for cosine similarity
    ▼
[FAISS Vector Index]      ← IndexFlatIP (inner product = cosine on normalized)
    │  Add, search, filter by source/modality
    ▼
[Retrieval]               ← Top-K cosine search
    │  Returns chunks with source citations
    ▼
[Ollama LLM]              ← Local model (llama3, deepseek, qwen, etc.)
    │  RAG prompt with retrieved context
    ▼
[Response]                ← Streamed to frontend chat UI
```

---

## Supported File Types

| Type     | Extension           | Processing              |
|----------|---------------------|-------------------------|
| PDF      | .pdf                | PyMuPDF page extraction |
| Image    | .png .jpg .jpeg     | Tesseract OCR           |
| Data     | .csv                | Pandas + text summary   |
| Logs     | .log .txt .json     | Direct text chunking    |

---

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) running locally (`ollama serve`)
- Tesseract OCR (optional, for image files)
  - Windows: https://github.com/UB-Mannheim/tesseract/wiki
  - macOS: `brew install tesseract`
  - Ubuntu: `sudo apt install tesseract-ocr`

---

## Environment Variables

| Variable       | Default                    | Description                        |
|----------------|----------------------------|------------------------------------|
| `OLLAMA_HOST`  | `http://localhost:11434`   | Ollama server URL                  |
| `OLLAMA_MODEL` | *(auto-detected)*          | Model name, e.g. `llama3:8b`       |
