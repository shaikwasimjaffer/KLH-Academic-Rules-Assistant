"""Central configuration for the KLH Academic Rules RAG Assistant."""

from pathlib import Path
import os

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Source document
PDF_PATH = Path(os.getenv("PDF_PATH", str(BASE_DIR / "KLH_Document.pdf")))
if not PDF_PATH.is_absolute():
    PDF_PATH = BASE_DIR / PDF_PATH

# Index output directory
DATA_DIR = BASE_DIR / "data"
CHUNKS_PATH = DATA_DIR / "chunks.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
BM25_TOKENS_PATH = DATA_DIR / "bm25_tokens.json"

# Gemini configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite").strip()

# Sarvam AI voice (Speech-to-Text) configuration
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()
SARVAM_STT_URL = os.getenv("SARVAM_STT_URL", "https://api.sarvam.ai/speech-to-text").strip()
SARVAM_STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4").strip()
SARVAM_STT_LANGUAGE = os.getenv("SARVAM_STT_LANGUAGE", "en-IN").strip()
SARVAM_STT_MODE = os.getenv("SARVAM_STT_MODE", "transcribe").strip()

# Chunking parameters (character-based, ~4 chars/token)
CHUNK_TARGET_CHARS = int(os.getenv("CHUNK_TARGET_CHARS", "1800"))
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "2400"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "300"))
TABLE_MAX_CHARS = int(os.getenv("TABLE_MAX_CHARS", "3200"))

# Retrieval parameters
TOP_K = int(os.getenv("TOP_K", "10"))
RRF_K = int(os.getenv("RRF_K", "60"))
MIN_DENSE_SCORE = float(os.getenv("MIN_DENSE_SCORE", "0.64"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))
