"""Central configuration for VeriSpeak.

Importing this module never validates API keys.  Keys are only required at the
moment an LLM call is actually made, which keeps text/tool-only development
paths usable without a Groq key.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths (anchored to the repository root so the app can run from any cwd)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CHROMA_DIR = DATA_DIR / "chroma_db"
OUTPUT_AUDIO_DIR = DATA_DIR / "output_audio"
TEMP_AUDIO_DIR = DATA_DIR / "temp_requests"
ENROLLMENT_AUDIO = DATA_DIR / "enrollment" / "my_voice.wav"

_legacy_db_env = os.getenv("LEGACY_DB_PATH")
if _legacy_db_env:
    LEGACY_DB_PATH = Path(_legacy_db_env)
    if not LEGACY_DB_PATH.is_absolute():
        LEGACY_DB_PATH = PROJECT_ROOT / LEGACY_DB_PATH
else:
    LEGACY_DB_PATH = DATA_DIR / "legacy_system.db"


class LLMConfigurationError(RuntimeError):
    """Raised when an LLM call is attempted without the required configuration."""


class Config:
    """Centralized configuration class for the VeriSpeak project."""

    # LLM settings ----------------------------------------------------------
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama-3.3-70b-versatile")
    LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "25.0"))
    LLM_MAX_RETRIES = max(0, int(os.getenv("LLM_MAX_RETRIES", "2")))
    ENABLE_LLM_GUARD = os.getenv("ENABLE_LLM_GUARD", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    # Neo4j graph memory ----------------------------------------------------
    NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "your_password")
    NEO4J_ENABLED = os.getenv("NEO4J_ENABLED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    NEO4J_CONNECTION_TIMEOUT = float(os.getenv("NEO4J_CONNECTION_TIMEOUT", "2.0"))
    NEO4J_OP_TIMEOUT = float(os.getenv("NEO4J_OP_TIMEOUT", "2.0"))
    NEO4J_MAX_CONSECUTIVE_FAILURES = max(
        1, int(os.getenv("NEO4J_MAX_CONSECUTIVE_FAILURES", "3"))
    )

    # Paths -----------------------------------------------------------------
    PROJECT_ROOT = PROJECT_ROOT
    DATA_DIR = DATA_DIR
    DOCUMENTS_DIR = DOCUMENTS_DIR
    CHROMA_DIR = CHROMA_DIR
    OUTPUT_AUDIO_DIR = OUTPUT_AUDIO_DIR
    TEMP_AUDIO_DIR = TEMP_AUDIO_DIR
    ENROLLMENT_AUDIO = ENROLLMENT_AUDIO
    LEGACY_DB_PATH = LEGACY_DB_PATH

    # Retrieval -------------------------------------------------------------
    RAG_MODE = os.getenv("RAG_MODE", "hybrid").strip().lower()
    if RAG_MODE not in {"dense", "normalized_dense", "hybrid"}:
        RAG_MODE = "hybrid"
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))

    # MCP -------------------------------------------------------------------
    MCP_SERVER_TIMEOUT = float(os.getenv("MCP_SERVER_TIMEOUT", "20.0"))
    MCP_AUTH_SECRET = (os.getenv("MCP_AUTH_SECRET") or "").strip() or None

    @classmethod
    def has_llm_key(cls) -> bool:
        return bool(cls.GROQ_API_KEY and cls.GROQ_API_KEY.strip())

    @classmethod
    def require_llm_key(cls) -> str:
        """Return the Groq key or fail with an actionable message."""
        if not cls.has_llm_key():
            raise LLMConfigurationError(
                "GROQ_API_KEY is not configured. Add it to .env (see "
                ".env.example) before using LLM-backed answers. "
                "Knowledge-base retrieval and MCP account/ticket tools can "
                "still be used without it."
            )
        return cls.GROQ_API_KEY

    @classmethod
    def validate(cls) -> str:
        """Explicit validation helper (kept for callers that want it)."""
        return cls.require_llm_key()
