"""Step 3: FastAPI Web Server for the KLH Academic Rules Assistant.

Serves both the RAG API endpoints and the static web portal UI from a single
process so judges can launch and demo everything with one command:

    uvicorn server:app --reload --port 8000
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import requests

import config
from rag import AcademicRAG

STATIC_DIR = Path(__file__).resolve().parent / "static"

_rag_engine: AcademicRAG | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _rag_engine
    _rag_engine = AcademicRAG()
    yield
    _rag_engine = None


app = FastAPI(
    title="KLH Academic Rules Assistant",
    description="RAG-powered assistant for KL Deemed to be University Y25 B.Tech. AI & DS regulations.",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=config.TOP_K, ge=1, le=15)


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(..., min_length=1)
    mime_type: str = Field(default="audio/webm", max_length=100)


@app.get("/")
def serve_index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(str(index_file), headers={"Cache-Control": "no-store"})


@app.get("/pdf")
def serve_pdf() -> FileResponse:
    if not config.PDF_PATH.exists():
        raise HTTPException(status_code=404, detail="KLH_Document.pdf not found")
    return FileResponse(str(config.PDF_PATH), media_type="application/pdf")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "index_loaded": _rag_engine is not None,
        "chunks": len(_rag_engine.retriever.chunks) if _rag_engine else 0,
        "chat_model": config.GEMINI_CHAT_MODEL,
        "embed_model": config.GEMINI_EMBED_MODEL,
        "source_document": config.PDF_PATH.name,
    }


@app.post("/api/ask")
def ask_question(payload: AskRequest) -> dict[str, Any]:
    if _rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG engine is not initialized.")
    try:
        return _rag_engine.ask(payload.question, top_k=payload.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/transcribe")
def transcribe_audio(payload: TranscribeRequest) -> dict[str, Any]:
    """Transcribe a voice prompt using Sarvam AI Speech-to-Text API."""
    if not config.SARVAM_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="SARVAM_API_KEY is not configured in .env.",
        )
    try:
        raw_b64 = payload.audio_base64.split(",")[-1].strip()
        audio_bytes = base64.b64decode(raw_b64)
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Empty audio recording.")
        if len(audio_bytes) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio recording too large (max 10 MB).")

        mime = (payload.mime_type or "audio/webm").split(";")[0].strip().lower()
        ext_map = {
            "audio/webm": "webm",
            "audio/ogg": "ogg",
            "audio/wav": "wav",
            "audio/x-wav": "wav",
            "audio/mp4": "mp4",
            "audio/m4a": "m4a",
            "audio/mpeg": "mp3",
            "audio/mp3": "mp3",
        }
        ext = ext_map.get(mime, "webm")
        if mime not in ext_map:
            mime = "audio/webm"

        resp = requests.post(
            config.SARVAM_STT_URL,
            headers={"api-subscription-key": config.SARVAM_API_KEY},
            data={
                "model": config.SARVAM_STT_MODEL,
                "language_code": config.SARVAM_STT_LANGUAGE,
                "mode": config.SARVAM_STT_MODE,
            },
            files={"file": (f"voice.{ext}", audio_bytes, mime)},
            timeout=30,
        )
        if resp.status_code >= 400:
            raise HTTPException(
                status_code=502,
                detail=f"Sarvam STT error ({resp.status_code}): {resp.text[:300]}",
            )

        body = resp.json()
        transcript = str(body.get("transcript", "")).strip()
        return {"transcript": transcript, "provider": "sarvam", "model": config.SARVAM_STT_MODEL}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice transcription failed: {exc}") from exc
