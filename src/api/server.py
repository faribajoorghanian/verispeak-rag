import logging
import os
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.agent.workflow import (
    AgentResponse,
    build_graph,
    build_text_graph,
    graph_service,
)
from src.config import (
    ENROLLMENT_AUDIO,
    LLMConfigurationError,
    OUTPUT_AUDIO_DIR,
    TEMP_AUDIO_DIR,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Compiled once at import.  Text mode lazily imports speech dependencies, so
# importing this module does not load SpeechBrain/Whisper/ONNX.
workflow_app = build_graph("voice")
text_workflow_app = build_text_graph()

TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VeriSpeak RAG API")

# Local Vite dev servers.  The API remains same-origin for production builds.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ProcessResponse(BaseModel):
    status: str
    transcript: str | None = None
    ai_response: str | None = None
    audio_url: str | None = None
    query_id: str | None = None
    route_used: str | None = None
    tools_called: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class TopDocumentInfo(BaseModel):
    doc_id: str | None = None
    count: int


class SpeakerAnalyticsResponse(BaseModel):
    speaker_id: str
    total_sessions: int
    total_queries_asked: int
    top_retrieved_documents: list[TopDocumentInfo]


class AskTextRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    speaker_id: str = Field(default="user_001", min_length=1, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    prior_query_id: str | None = Field(default=None, max_length=128)
    # Development/evaluation mode defaults to verified; tests can explicitly
    # exercise the unverified path by sending false.
    is_verified: bool = Field(default=True)
    # Write actions require an explicit second turn (or the UI confirm button).
    confirm_action: bool = Field(default=False)
    idempotency_key: str | None = Field(default=None, max_length=200)


class AskTextResponse(AgentResponse):
    """Structured agent response plus request metadata for /ask-text."""

    status: str = "accepted"
    query_id: str | None = None


@app.post("/ask", response_model=ProcessResponse)
async def process_voice_query(
    audio_file: UploadFile = File(...),
    session_id: str | None = Form(default=None),
    speaker_id: str = Form(default="user_001"),
    prior_query_id: str | None = Form(default=None),
    confirm_action: bool = Form(default=True),
    idempotency_key: str | None = Form(default=None),
):
    # FastAPI cannot use default_factory with Form(); generate inside instead.
    if session_id is None:
        session_id = str(uuid.uuid4())

    safe_name = os.path.basename(audio_file.filename or "input.wav")
    temp_path = TEMP_AUDIO_DIR / f"temp_{uuid.uuid4().hex}_{safe_name}"

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(audio_file.file, buffer)

        initial_state = {
            "audio_path": str(temp_path),
            "enrollment_audio": str(ENROLLMENT_AUDIO),
            "transcript": None,
            "query": None,
            "ai_response": None,
            "output_audio_path": None,
            "status": "pending",
            "speaker_id": speaker_id,
            "session_id": session_id,
            "is_verified": True,
            "confirm_action": confirm_action,
            "idempotency_key": idempotency_key,
            "prior_query_id": prior_query_id,
            "current_query_id": None,
            "retrieved_chunk_ids": [],
            "mode": "voice",
        }

        final_state = await workflow_app.ainvoke(initial_state)

        if final_state.get("status") == "rejected":
            return ProcessResponse(status="rejected")

        output_path = final_state.get("output_audio_path")
        output_filename = os.path.basename(output_path) if output_path else None
        audio_url = f"/audio/{output_filename}" if output_filename else None
        agent = final_state.get("agent_response") or {}

        return ProcessResponse(
            status=final_state.get("status", "accepted"),
            transcript=final_state.get("transcript"),
            ai_response=final_state.get("ai_response"),
            audio_url=audio_url,
            query_id=final_state.get("current_query_id"),
            route_used=agent.get("route_used"),
            tools_called=agent.get("tools_called", []),
            sources=agent.get("sources", []),
        )

    except LLMConfigurationError as exc:
        logger.error("LLM configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("API Error: %s", exc)
        raise HTTPException(status_code=500, detail="Internal Server Error") from exc
    finally:
        Path(temp_path).unlink(missing_ok=True)


@app.post("/ask-text", response_model=AskTextResponse)
async def process_text_query(payload: AskTextRequest):
    """Run the LangGraph agent directly, bypassing voice auth/STT/TTS."""
    session_id = payload.session_id or str(uuid.uuid4())

    initial_state = {
        "audio_path": None,
        "enrollment_audio": str(ENROLLMENT_AUDIO),
        "transcript": payload.query,
        "query": payload.query,
        "ai_response": None,
        "output_audio_path": None,
        "status": "accepted",
        "speaker_id": payload.speaker_id,
        "session_id": session_id,
        "is_verified": payload.is_verified,
        "confirm_action": payload.confirm_action,
        "idempotency_key": payload.idempotency_key,
        "prior_query_id": payload.prior_query_id,
        "current_query_id": None,
        "retrieved_chunk_ids": [],
        "mode": "text",
    }

    try:
        final_state = await text_workflow_app.ainvoke(initial_state)
        agent_response = final_state.get("agent_response")
        if not agent_response:
            raise HTTPException(
                status_code=500, detail="Agent did not return a structured response"
            )

        return AskTextResponse(
            status=final_state.get("status", "accepted"),
            query_id=final_state.get("current_query_id"),
            **agent_response,
        )

    except HTTPException:
        raise
    except LLMConfigurationError as exc:
        logger.error("LLM configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Text API Error: %s", exc)
        raise HTTPException(status_code=500, detail="Internal Server Error") from exc


@app.get("/analytics/speaker/{speaker_id}", response_model=SpeakerAnalyticsResponse)
async def get_speaker_analytics(speaker_id: str):
    try:
        analytics = await graph_service.get_speaker_analytics(speaker_id)
        return analytics
    except Exception as exc:
        logger.error("Analytics API Error: %s", exc)
        raise HTTPException(
            status_code=500, detail="Failed to fetch speaker analytics"
        ) from exc


@app.get("/audio/{filename}")
def get_audio(filename: str):
    # Serve from the exact directory where TTSBackend writes files.
    safe_name = os.path.basename(filename)
    if safe_name != filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid audio filename")

    file_path = OUTPUT_AUDIO_DIR / safe_name
    if file_path.is_file():
        return FileResponse(str(file_path), media_type="audio/mpeg")
    raise HTTPException(status_code=404, detail="Audio file not found")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_configured": bool(os.getenv("GROQ_API_KEY")),
        "output_audio_dir": str(OUTPUT_AUDIO_DIR),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
