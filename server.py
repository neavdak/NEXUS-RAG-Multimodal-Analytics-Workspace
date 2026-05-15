"""
NEXUS RAG — Backend Server (backend/server.py)
================================================
FastAPI server handling:
  - File ingestion (PDF, image, CSV, log)
  - Chunking & embedding
  - FAISS vector search
  - Ollama LLM API calls (local)
  - Report generation

SETUP:
  pip install fastapi uvicorn faiss-cpu sentence-transformers
              pymupdf pillow pytesseract pandas python-multipart httpx

  # Make sure Ollama is running: ollama serve
  # Optionally set model: set OLLAMA_MODEL=llama3
  uvicorn server:app --reload --port 8000
"""

import os
import io
import json
import time
import uuid
import base64
import logging
from pathlib import Path
from typing  import Optional

import httpx
import faiss
import numpy  as np
import pandas as pd

from fastapi              import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses    import JSONResponse
from pydantic             import BaseModel
from sentence_transformers import SentenceTransformer

# ── Optional heavy dependencies (graceful fallback) ──────────
try:
    import fitz          # PyMuPDF
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

try:
    from PIL import Image
    import pytesseract
    HAS_OCR = True
except ImportError:
    HAS_OCR = False

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(message)s")
log = logging.getLogger("nexus")

# ── App ───────────────────────────────────────────────────────
app = FastAPI(title="NEXUS RAG API", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Globals ───────────────────────────────────────────────────
EMBED_MODEL  = SentenceTransformer("all-MiniLM-L6-v2")  # 384-dim, fast
EMBED_DIM    = 384
INDEX        = faiss.IndexFlatIP(EMBED_DIM)             # cosine via normalized vecs
CHUNKS: list[dict] = []                                 # [{text, source, page, chunk_id}]
OLLAMA_BASE  = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "")       # auto-detected if empty
UPLOAD_DIR   = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


def get_ollama_model() -> str:
    """Return configured model or auto-pick the first available Ollama model."""
    if OLLAMA_MODEL:
        return OLLAMA_MODEL
    try:
        r = httpx.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
        models = r.json().get("models", [])
        if models:
            name = models[0]["name"]
            log.info(f"Auto-selected Ollama model: {name}")
            return name
    except Exception as e:
        log.warning(f"Could not reach Ollama to list models: {e}")
    return "llama3"   # last-resort default


def call_ollama(messages: list[dict], system: str | None = None) -> str:
    """Send a chat request to Ollama and return the assistant reply."""
    model = get_ollama_model()
    payload_messages = []
    if system:
        payload_messages.append({"role": "system", "content": system})
    payload_messages.extend(messages)
    try:
        resp = httpx.post(
            f"{OLLAMA_BASE}/api/chat",
            json={"model": model, "messages": payload_messages, "stream": False},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"Ollama error {e.response.status_code}: {e.response.text}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ollama connection error: {e}")


# ════════════════════════════════════════════════════════════
#   INGESTION
# ════════════════════════════════════════════════════════════

def chunk_text(text: str, source: str, chunk_size: int = 400, overlap: int = 50) -> list[dict]:
    """Split text into overlapping chunks."""
    words  = text.split()
    chunks = []
    i      = 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "source":   source,
            "text":     chunk,
            "page":     None,
        })
        i += chunk_size - overlap
    return chunks


def ingest_pdf(path: Path) -> list[dict]:
    if not HAS_FITZ:
        return chunk_text(f"[PDF: {path.name} — PyMuPDF not installed]", path.name)
    doc    = fitz.open(str(path))
    chunks = []
    for page_num, page in enumerate(doc, 1):
        text   = page.get_text()
        pchunks = chunk_text(text, path.name)
        for c in pchunks:
            c["page"] = page_num
        chunks.extend(pchunks)
    doc.close()
    log.info(f"PDF {path.name}: {len(chunks)} chunks from {len(doc)} pages")
    return chunks


def ingest_image(path: Path) -> list[dict]:
    if not HAS_OCR:
        return [{"chunk_id": str(uuid.uuid4()), "source": path.name,
                 "text": f"[Image: {path.name} — pytesseract not installed]", "page": None}]
    img  = Image.open(str(path))
    text = pytesseract.image_to_string(img)
    return chunk_text(text or f"[Image with no extractable text: {path.name}]", path.name)


def ingest_csv(path: Path) -> list[dict]:
    df   = pd.read_csv(str(path))
    text = df.to_string(index=False, max_rows=500)
    desc = f"CSV file {path.name}: {len(df)} rows × {len(df.columns)} columns. Columns: {', '.join(df.columns)}\n\n"
    return chunk_text(desc + text, path.name)


def ingest_text(path: Path) -> list[dict]:
    text = path.read_text(errors="replace")
    return chunk_text(text, path.name)


def ingest_file(path: Path) -> list[dict]:
    ext = path.suffix.lower()
    if ext == ".pdf":                           return ingest_pdf(path)
    if ext in (".png", ".jpg", ".jpeg", ".webp"): return ingest_image(path)
    if ext == ".csv":                           return ingest_csv(path)
    return ingest_text(path)                    # .txt, .log, .json, etc.


def embed_and_index(chunks: list[dict]) -> None:
    """Embed chunks and add to FAISS index."""
    global CHUNKS, INDEX
    texts   = [c["text"] for c in chunks]
    vecs    = EMBED_MODEL.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    vecs_np = np.array(vecs, dtype=np.float32)
    INDEX.add(vecs_np)
    CHUNKS.extend(chunks)
    log.info(f"Indexed {len(chunks)} new chunks. Total: {len(CHUNKS)}")


# ════════════════════════════════════════════════════════════
#   RETRIEVAL
# ════════════════════════════════════════════════════════════

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    if len(CHUNKS) == 0:
        return []
    q_vec = EMBED_MODEL.encode([query], normalize_embeddings=True)
    q_np  = np.array(q_vec, dtype=np.float32)
    scores, idxs = INDEX.search(q_np, min(top_k, len(CHUNKS)))
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < len(CHUNKS):
            results.append({**CHUNKS[idx], "score": float(score)})
    return results


# ════════════════════════════════════════════════════════════
#   API ROUTES
# ════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    model = get_ollama_model()
    return {"status": "ok", "chunks": len(CHUNKS), "version": "2.1.0", "llm": f"ollama/{model}"}


@app.post("/ingest")
async def ingest_endpoint(file: UploadFile = File(...)):
    """Upload and ingest a file into the vector store."""
    dest = UPLOAD_DIR / file.filename
    dest.write_bytes(await file.read())
    try:
        chunks = ingest_file(dest)
        embed_and_index(chunks)
        return {
            "filename":   file.filename,
            "chunks":     len(chunks),
            "total_docs": len(set(c["source"] for c in CHUNKS)),
            "total_chunks": len(CHUNKS),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class QueryRequest(BaseModel):
    query:   str
    top_k:   int = 5
    history: list[dict] = []


@app.post("/query")
async def query_endpoint(req: QueryRequest):
    """RAG query: retrieve chunks, send to Ollama, return answer."""
    chunks = retrieve(req.query, req.top_k)

    if chunks:
        context = "\n\n---\n\n".join(
            f"[Source: {c['source']}{'  Page: '+str(c['page']) if c['page'] else ''}]\n{c['text']}"
            for c in chunks
        )
        system = (
            "You are NEXUS, a multimodal RAG assistant. Answer the user's question using "
            "ONLY the retrieved context below. Cite sources explicitly. If the context doesn't "
            "contain the answer, say so clearly.\n\n"
            f"RETRIEVED CONTEXT:\n{context}"
        )
    else:
        system = (
            "You are NEXUS, a multimodal RAG assistant. No documents have been ingested yet. "
            "Tell the user to upload documents first."
        )

    messages = req.history + [{"role": "user", "content": req.query}]
    answer   = call_ollama(messages, system)

    return {
        "answer":  answer,
        "sources": [{"source": c["source"], "score": c["score"], "page": c["page"]} for c in chunks],
    }


@app.post("/report")
async def generate_report():
    """Generate a full analytical report across all ingested documents."""
    if not CHUNKS:
        raise HTTPException(status_code=400, detail="No documents ingested yet.")

    sources    = list(set(c["source"] for c in CHUNKS))
    sample_txt = "\n\n".join(c["text"][:300] for c in CHUNKS[:10])

    prompt = (
        f"You have access to {len(CHUNKS)} text chunks from {len(sources)} documents: "
        f"{', '.join(sources)}.\n\nSample content:\n{sample_txt}\n\n"
        "Generate a structured analytical report with:\n"
        "1. Executive Summary (3-4 sentences)\n"
        "2. Key Findings (4-5 bullet points)\n"
        "3. Cross-document Insights\n"
        "4. Recommended Next Steps\n\n"
        "Be specific and reference actual document names."
    )

    report = call_ollama([{"role": "user", "content": prompt}])

    return {
        "report":    report,
        "documents": sources,
        "chunks":    len(CHUNKS),
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


@app.get("/docs-list")
def docs_list():
    sources = {}
    for c in CHUNKS:
        s = c["source"]
        sources[s] = sources.get(s, 0) + 1
    return [{"name": k, "chunks": v} for k, v in sources.items()]


@app.delete("/reset")
def reset_index():
    global CHUNKS, INDEX
    CHUNKS = []
    INDEX  = faiss.IndexFlatIP(EMBED_DIM)
    return {"status": "reset", "chunks": 0}


# ── Dev entrypoint ────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
