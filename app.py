"""
app.py — Flask entry point for the Local AI Knowledge Base.
"""

import os
import json
from pathlib import Path

from flask import (
    Flask, render_template, request, jsonify,
    Response, stream_with_context
)
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

load_dotenv()

# ── App Setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret")

UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "./static/uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

# ── Core Imports (lazy-safe) ──────────────────────────────────────────────────
from core.database  import FileRecord, get_session, init_db
from core.scanner   import scan_directory, search_files, get_files_by_ids, mark_indexed
from core.vector_store import index_files, semantic_search, clear_index, get_index_stats
from core.stt_engine   import transcribe
from core.llm_manager  import list_models, pull_model_stream, chat_with_rag, delete_model

init_db()

DEFAULT_DOCS_PATH = os.getenv("PATH_TO_DOCS", "C:/Users/Akash/Documents/College")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE ROUTES
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat")
def chat():
    return render_template("chat.html")


# ═════════════════════════════════════════════════════════════════════════════
# SCANNER  /api/scanner/*
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/api/scanner/scan", methods=["POST"])
def api_scan():
    """Trigger a directory scan and store results in SQLite."""
    data = request.get_json(silent=True) or {}
    path = data.get("path", DEFAULT_DOCS_PATH)

    if not os.path.isdir(path):
        return jsonify({"error": f"Directory not found: {path}"}), 400

    stats = scan_directory(path)
    return jsonify({"status": "ok", "stats": stats, "path": path})


@app.route("/api/scanner/search")
def api_search_files():
    """Search file metadata by name."""
    query = request.args.get("q", "").strip()
    limit = int(request.args.get("limit", 50))
    results = search_files(query, limit)
    return jsonify({"results": results, "count": len(results)})


# ═════════════════════════════════════════════════════════════════════════════
# INDEXING  /api/index/*
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/api/index/load", methods=["POST"])
def api_load_to_brain():
    """Index selected files into ChromaDB."""
    data     = request.get_json(silent=True) or {}
    file_ids = data.get("file_ids", [])

    if not file_ids:
        return jsonify({"error": "No file IDs provided."}), 400

    records = get_files_by_ids(file_ids)
    if not records:
        return jsonify({"error": "No matching files found."}), 404

    stats = index_files(records)
    mark_indexed([r.id for r in records], indexed=True)

    return jsonify({"status": "ok", "stats": stats})


@app.route("/api/index/clear", methods=["POST"])
def api_clear_index():
    """Wipe the ChromaDB collection."""
    from core.database import get_session, FileRecord
    result = clear_index()

    # Reset is_indexed flags
    session = get_session()
    try:
        session.query(FileRecord).update({"is_indexed": False})
        session.commit()
    finally:
        session.close()

    return jsonify(result)


@app.route("/api/index/stats")
def api_index_stats():
    return jsonify(get_index_stats())


@app.route("/api/files/<int:file_id>/summarize", methods=["POST"])
def api_summarize_file(file_id: int):
    """Generate and save a summary for a single file."""
    from core.vector_store import _extract_text
    from core.llm_manager  import summarize_document

    data       = request.get_json(silent=True) or {}
    model_name = data.get("model", "gemma3:1b")

    session = get_session()
    try:
        record = session.query(FileRecord).filter_by(id=file_id).first()
        if not record:
            return jsonify({"error": "File not found."}), 404

        # Extract text
        text = _extract_text(record.path)
        if not text.strip():
            return jsonify({"error": "No text could be extracted."}), 400

        # Generate summary
        summary = summarize_document(text, model_name)

        # Save to database
        record.summary = summary
        session.commit()

        return jsonify({
            "status":   "ok",
            "file_id":  file_id,
            "file_name": record.name,
            "summary":  summary
        })
    except Exception as e:
        session.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        session.close()


@app.route("/api/files/summarize-batch", methods=["POST"])
def api_summarize_batch():
    """Generate summaries for multiple files at once."""
    from core.vector_store import _extract_text
    from core.llm_manager  import summarize_document

    data       = request.get_json(silent=True) or {}
    file_ids   = data.get("file_ids", [])
    model_name = data.get("model", "gemma3:1b")

    if not file_ids:
        return jsonify({"error": "No file IDs provided."}), 400

    session = get_session()
    results = {"success": [], "errors": []}

    try:
        records = session.query(FileRecord).filter(
            FileRecord.id.in_(file_ids)
        ).all()

        for record in records:
            try:
                text    = _extract_text(record.path)
                summary = summarize_document(text, model_name)
                record.summary = summary
                results["success"].append({
                    "file_id":  record.id,
                    "file_name": record.name,
                    "summary":  summary
                })
            except Exception as e:
                results["errors"].append({
                    "file_id": record.id,
                    "error":   str(e)
                })

        session.commit()
        return jsonify({"status": "ok", "results": results})

    except Exception as e:
        session.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        session.close()


@app.route("/api/files/<int:file_id>/summary")
def api_get_summary(file_id: int):
    """Fetch saved summary for a file."""
    session = get_session()
    try:
        record = session.query(FileRecord).filter_by(id=file_id).first()
        if not record:
            return jsonify({"error": "File not found."}), 404
        return jsonify({
            "file_id":  file_id,
            "file_name": record.name,
            "summary":  record.summary or "No summary yet."
        })
    finally:
        session.close()


# ═════════════════════════════════════════════════════════════════════════════
# VOICE  /api/voice/*
# ═════════════════════════════════════════════════════════════════════════════

ALLOWED_AUDIO = {"wav", "mp3", "webm", "ogg", "m4a"}

def _allowed_audio(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_AUDIO


@app.route("/api/voice/transcribe", methods=["POST"])
def api_transcribe():
    """Receive an audio file, run Whisper, return transcribed text."""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file in request."}), 400

    audio_file = request.files["audio"]
    if not _allowed_audio(audio_file.filename or ""):
        # Accept any blob — save as .wav
        filename = "recording.wav"
    else:
        filename = secure_filename(audio_file.filename)

    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    audio_file.save(save_path)

    result = transcribe(save_path)

    # Clean up temp file
    try:
        os.remove(save_path)
    except OSError:
        pass

    return jsonify(result)


# ═════════════════════════════════════════════════════════════════════════════
# LLM / MODELS  /api/models/*
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/api/models/list")
def api_list_models():
    return jsonify({"models": list_models()})


@app.route("/api/models/pull/<path:model_name>")
def api_pull_model(model_name: str):
    """Stream pull progress via SSE."""
    return Response(
        stream_with_context(pull_model_stream(model_name)),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/models/delete", methods=["POST"])
def api_delete_model():
    data = request.get_json(silent=True) or {}
    name = data.get("name", "")
    if not name:
        return jsonify({"error": "Model name required."}), 400
    return jsonify(delete_model(name))


# ═════════════════════════════════════════════════════════════════════════════
# CHAT / RAG  /api/chat/*
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/api/chat/stream", methods=["POST"])
def api_chat_stream():
    """
    Accept a query + optional history, run semantic search,
    then stream the LLM answer via SSE.
    """
    data       = request.get_json(silent=True) or {}
    query      = data.get("query", "").strip()
    model_name = data.get("model", "llama3")
    history    = data.get("history", [])
    top_k      = int(data.get("top_k", 5))

    if not query:
        return jsonify({"error": "Empty query."}), 400

    context_chunks = semantic_search(query, n_results=top_k)

    def generate():
        # First, emit the context sources so the UI can display them
        sources = [
            {"file_name": c["file_name"], "score": c["score"]}
            for c in context_chunks
        ]
        yield f"data: {json.dumps({'sources': sources})}\n\n"

        # Then stream the LLM tokens
        yield from chat_with_rag(query, context_chunks, model_name, history)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/search/semantic")
def api_semantic_search():
    """Pure semantic search — returns top chunks without LLM."""
    query = request.args.get("q", "").strip()
    top_k = int(request.args.get("k", 5))
    if not query:
        return jsonify({"results": []})
    results = semantic_search(query, n_results=top_k)
    return jsonify({"results": results, "count": len(results)})


# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)