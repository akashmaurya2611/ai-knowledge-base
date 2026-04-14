"""
stt_engine.py — Offline speech-to-text using OpenAI Whisper (CPU-optimised).
"""

import os
import warnings
from pathlib import Path
from typing import Optional

import whisper
from dotenv import load_dotenv

load_dotenv()

# Suppress FP16 warning on CPU
warnings.filterwarnings("ignore", message="FP16 is not supported on CPU")

_model: Optional[whisper.Whisper] = None
WHISPER_MODEL = "base"   # good balance of speed vs accuracy on Ryzen 5 CPU


def _get_model() -> whisper.Whisper:
    """Lazy-load the Whisper model (cached for the process lifetime)."""
    global _model
    if _model is None:
        _model = whisper.load_model(WHISPER_MODEL, device="cpu")
    return _model


def transcribe(audio_path: str) -> dict:
    """
    Transcribe a .wav / .mp3 / .webm file using Whisper on CPU.

    Returns:
        {
            "text":     str,      # transcribed text
            "language": str,      # detected language code
            "status":   "ok" | "error",
            "error":    str | None
        }
    """
    if not os.path.exists(audio_path):
        return {"text": "", "language": "", "status": "error",
                "error": f"File not found: {audio_path}"}

    try:
        model  = _get_model()
        result = model.transcribe(
            audio_path,
            fp16=False,          # CPU doesn't support FP16
            language=None,       # auto-detect
            verbose=False,
        )
        return {
            "text":     result.get("text", "").strip(),
            "language": result.get("language", "en"),
            "status":   "ok",
            "error":    None,
        }
    except Exception as e:
        return {"text": "", "language": "", "status": "error", "error": str(e)}