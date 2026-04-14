"""
llm_manager.py — Ollama integration with speed-optimised RAG prompting.
"""

import json
from typing import Generator

import ollama   
from dotenv import load_dotenv

load_dotenv()

# ── RAG System Prompt ─────────────────────────────────────────
RAG_SYSTEM_PROMPT = """You are a precise technical assistant for a local knowledge base.

Rules:
1. Answer ONLY from the document context provided inside <context> tags.
2. If context is insufficient, use your knowledge — but say so briefly.
3. Be concise. No padding, no repetition.
4. Use bullet points or numbered lists for multi-step answers.
5. Cite the source filename in brackets e.g. [notes.pdf] after each fact.
6. If you don't know, say: "Not found in indexed documents." """


# ── Model list ────────────────────────────────────────────────

def list_models() -> list[dict]:
    try:
        response = ollama.list()
        return [
            {
                "name":     m.model,
                "size_gb":  round(m.size / 1e9, 2),
                "modified": str(m.modified_at),
                "family":   m.details.family if m.details else "",
            }
            for m in response.models
        ]
    except Exception as e:
        return [{"error": str(e)}]


# ── Pull model ────────────────────────────────────────────────

def pull_model_stream(model_name: str) -> Generator[str, None, None]:
    try:
        for chunk in ollama.pull(model_name, stream=True):
            data = {
                "status":    chunk.get("status", ""),
                "completed": chunk.get("completed", 0),
                "total":     chunk.get("total", 0),
            }
            yield f"data: {json.dumps(data)}\n\n"
        yield f"data: {json.dumps({'status': 'done'})}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'status': 'error', 'error': str(e)})}\n\n"


# ── RAG Chat ──────────────────────────────────────────────────

def chat_with_rag(
    query: str,
    context_chunks: list[dict],
    model_name: str = "gemma3:1b",
    history: list[dict] = None,
) -> Generator[str, None, None]:
    history = history or []

    # Build context — only use top 3 chunks to keep prompt short
    if context_chunks:
        ctx_lines = []
        for i, chunk in enumerate(context_chunks[:3], 1):
            ctx_lines.append(
                f"[{i}] {chunk['file_name']}:\n{chunk['text'][:600]}"
            )
        context_text = "\n\n---\n\n".join(ctx_lines)
        user_message = (
            f"<context>\n{context_text}\n</context>\n\n"
            f"Question: {query}\n\n"
            f"Answer concisely:"
        )
    else:
        user_message = (
            f"No documents indexed yet.\n\n"
            f"Question: {query}\n\n"
            f"Answer from general CS knowledge:"
        )

    messages = [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        *history[-6:],    # only last 3 turns to keep context short
        {"role": "user",   "content": user_message},
    ]

    try:
        for chunk in ollama.chat(
            model=model_name,
            messages=messages,
            stream=True,
            options={
                "num_predict": 400,    # max tokens — enough for a complete answer
                "num_ctx":     2048,   # small context = faster inference
                "temperature": 0.2,    # low = factual, consistent
                "top_k":       20,     # limits token sampling pool
                "top_p":       0.8,
                "repeat_penalty": 1.1, # avoids repetition
                "num_thread":  4,      # use all Ryzen 5 cores
            },
        ):
            token = chunk.get("message", {}).get("content", "")
            if token:
                yield f"data: {json.dumps({'token': token})}\n\n"
        yield f"data: {json.dumps({'token': '', 'done': True})}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"


# ── Delete model ──────────────────────────────────────────────

def delete_model(model_name: str) -> dict:
    try:
        ollama.delete(model_name)
        return {"status": "ok", "message": f"Model '{model_name}' deleted."}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ── Summarize ─────────────────────────────────────────────────

def summarize_document(text: str, model_name: str = "gemma3:1b") -> str:
    trimmed = text[:3000].strip()
    if not trimmed:
        return "No content to summarize."

    prompt = (
        "Summarize this document in exactly 5 concise bullet points.\n"
        "Be specific and technical. No padding.\n\n"
        f"Document:\n{trimmed}\n\n"
        "Summary:"
    )

    try:
        response = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            options={
                "num_predict": 250,
                "temperature": 0.1,
                "num_ctx":     4096,
                "num_thread":  4,
            },
        )
        return response["message"]["content"].strip()
    except Exception as e:
        return f"Summary error: {str(e)}"