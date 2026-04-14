"""
vector_store.py — ChromaDB + Sentence-Transformers for semantic indexing & search.
Optimized for speed and accuracy on CPU.
"""

import os
import re
from pathlib import Path
from typing import Optional

import fitz                          # PyMuPDF
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH      = os.getenv("CHROMA_DB_PATH", "./chroma_db")
COLLECTION_NAME  = "knowledge_base"

# ── Model choices ─────────────────────────────────────────────
# Embedder: best accuracy/speed balance for RAG on CPU
EMBED_MODEL_NAME   = "BAAI/bge-small-en-v1.5"

# Reranker: re-scores top chunks for higher precision
RERANK_MODEL_NAME  = "cross-encoder/ms-marco-MiniLM-L-2-v2"

CHUNK_SIZE         = 600
CHUNK_OVERLAP      = 80
RERANK_TOP_N       = 5    # final chunks sent to LLM after reranking

# ── Lazy singletons ───────────────────────────────────────────
_embedder: Optional[SentenceTransformer] = None
_reranker: Optional[CrossEncoder]        = None
_chroma_client                           = None
_collection                              = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(
            EMBED_MODEL_NAME,
            device="cpu",
        )
    return _embedder


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(
            RERANK_MODEL_NAME,
            device="cpu",
            max_length=512,
        )
    return _reranker


def _get_collection():
    global _chroma_client, _collection
    if _chroma_client is None:
        os.makedirs(CHROMA_PATH, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    if _collection is None:
        _collection = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


# ── Text Extraction ───────────────────────────────────────────

def _extract_text(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        doc = fitz.open(file_path)
        return "\n".join(page.get_text() for page in doc)
    if ext == ".docx":
        from docx import Document
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)
    if ext in {".txt", ".py", ".cpp"}:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    return ""


def _chunk_text(text: str) -> list[str]:
    """
    Smart chunking:
    1. Try to split on paragraph boundaries first
    2. Fall back to character-based chunking
    """
    text = re.sub(r"\s+", " ", text).strip()

    # Split on double newlines (paragraphs) first
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]

    chunks  = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) <= CHUNK_SIZE:
            current = (current + " " + para).strip()
        else:
            if current:
                chunks.append(current)
            # If single paragraph is too long, split by characters
            if len(para) > CHUNK_SIZE:
                start = 0
                while start < len(para):
                    end = start + CHUNK_SIZE
                    chunks.append(para[start:end])
                    start += CHUNK_SIZE - CHUNK_OVERLAP
            else:
                current = para

    if current:
        chunks.append(current)

    return [c for c in chunks if len(c.strip()) > 30]


# ── Public API ────────────────────────────────────────────────

def index_files(file_records: list) -> dict:
    """Embed and store chunks for a list of FileRecord objects."""
    collection = _get_collection()
    embedder   = _get_embedder()
    stats      = {"indexed": 0, "chunks": 0, "errors": []}

    for record in file_records:
        try:
            text = _extract_text(record.path)
            if not text.strip():
                stats["errors"].append(f"No text: {record.name}")
                continue

            chunks = _chunk_text(text)
            if not chunks:
                continue

            # BGE models need a query prefix for better accuracy
            prefixed = [f"passage: {c}" for c in chunks]

            embeddings = embedder.encode(
                prefixed,
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).tolist()

            ids       = [f"{record.id}_chunk_{i}" for i in range(len(chunks))]
            metadatas = [
                {
                    "file_id":    record.id,
                    "file_name":  record.name,
                    "file_path":  record.path,
                    "chunk_index": i,
                }
                for i in range(len(chunks))
            ]

            collection.upsert(
                ids=ids,
                documents=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            stats["indexed"] += 1
            stats["chunks"]  += len(chunks)

        except Exception as e:
            stats["errors"].append(f"{record.name}: {e}")

    return stats


def semantic_search(query: str, n_results: int = 5) -> list[dict]:
    """
    Two-stage retrieval:
    Stage 1 — Bi-encoder (fast): fetch top 15 candidates from ChromaDB
    Stage 2 — Cross-encoder (accurate): rerank to top n_results
    """
    collection = _get_collection()
    embedder   = _get_embedder()

    # Stage 1 — embed query with BGE prefix
    query_embedding = embedder.encode(
        [f"query: {query}"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()

    total = collection.count()
    if total == 0:
        return []

    fetch_n = min(15, total)   # fetch more candidates for reranking

    try:
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=fetch_n,
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        return []

    docs      = results["documents"][0]
    metas     = results["metadatas"][0]
    distances = results["distances"][0]

    if not docs:
        return []

    # Stage 2 — rerank with cross-encoder
    reranker = _get_reranker()
    pairs    = [[query, doc] for doc in docs]

    try:
        scores = reranker.predict(pairs, show_progress_bar=False)
    except Exception:
        # Fall back to cosine scores if reranker fails
        scores = [1 - d for d in distances]

    # Zip and sort by reranker score
    combined = sorted(
        zip(scores, docs, metas),
        key=lambda x: x[0],
        reverse=True,
    )[:min(n_results, RERANK_TOP_N)]

    return [
        {
            "text":       doc,
            "file_name":  meta.get("file_name"),
            "file_path":  meta.get("file_path"),
            "chunk_index": meta.get("chunk_index"),
            "score":      round(float(score), 4),
        }
        for score, doc, meta in combined
    ]


def clear_index() -> dict:
    global _collection
    try:
        _get_collection()
        _chroma_client.delete_collection(COLLECTION_NAME)
        _collection = None
        _get_collection()
        return {"status": "ok", "message": "Index cleared successfully."}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_index_stats() -> dict:
    try:
        return {"count": _get_collection().count()}
    except Exception:
        return {"count": 0}