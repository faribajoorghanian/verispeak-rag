import asyncio
import logging
import os
import shutil
import uuid
from pathlib import Path

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.agent.workflow import (
    AgentResponse,
    GraphUnavailableError,
    build_graph,
    build_text_graph,
    erase_speaker_graph_data,
    fetch_speaker_analytics,
)
from src.config import (
    ENROLLMENT_AUDIO,
    LLMConfigurationError,
    OUTPUT_AUDIO_DIR,
    TEMP_AUDIO_DIR,
)
from src.mcp_server import legacy_db
from src.pipeline.voice_embedding import (
    blob_to_embedding,
    embedding_to_blob,
    extract_voice_embedding,
    model_available,
)
from src.security.auth import (
    ACTIVE_ACCOUNT_STATUS,
    AuthSession,
    VOICE_MATCH_THRESHOLD,
    cosine_similarity,
    create_session,
    resolve_session,
    revoke_session,
    revoke_sessions_for_speaker,
    validate_password,
    validate_pin,
    verify_secret,
)
from src.security.privacy import delete_voice_artifacts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Compiled once at import. Text mode lazily imports speech dependencies, so
# importing this module does not load SpeechBrain/Whisper/ONNX.
workflow_app = build_graph("voice")
text_workflow_app = build_text_graph()

TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

AUTH_REQUIRED_MESSAGE = (
    "دسترسی مهمان غیرفعال است. برای استفاده از دستیار ابتدا وارد شوید."
)
INVALID_CREDENTIALS_MESSAGE = "شناسه کاربری یا گذرواژه نادرست است."
DEVICE_NOT_TRUSTED_MESSAGE = (
    "این دستگاه هنوز تأیید نشده است. ابتدا یک‌بار با گذرواژه وارد شوید."
)
INVALID_PIN_MESSAGE = "رمز چهاررقمی نادرست است."
PIN_LOCKED_MESSAGE = (
    "پس از سه تلاش ناموفق، اعتماد این دستگاه لغو شد. "
    "برای ادامه دوباره با گذرواژه وارد شوید."
)
VOICE_MISMATCH_MESSAGE = "تأیید هویت صوتی ناموفق بود."
ACCOUNT_INACTIVE_MESSAGE = "حساب کاربری فعال نیست."
ACCOUNT_NOT_FOUND_MESSAGE = "حساب کاربری یافت نشد."
GRAPH_UNAVAILABLE_MESSAGE = "سرویس حافظه گراف در دسترس نیست."
VOICE_MODEL_UNAVAILABLE_MESSAGE = "سرویس تشخیص صدا در دسترس نیست."

app = FastAPI(title="VeriSpeak RAG API")

# Local Vite dev servers. The API remains same-origin for production builds.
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
    answer: str | None = None
    ai_response: str | None = None
    audio_url: str | None = None
    query_id: str | None = None
    route_used: str | None = None
    tools_called: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    latency_ms: float | None = None
    confirmation_required: bool = False
    pending_action: dict | None = None


class TopDocumentInfo(BaseModel):
    doc_id: str | None = None
    count: int


class SpeakerAnalyticsResponse(BaseModel):
    speaker_id: str
    total_sessions: int
    total_queries_asked: int
    top_retrieved_documents: list[TopDocumentInfo]


class LoginPasswordRequest(BaseModel):
    speaker_id: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=4, max_length=256)
    device_id: str = Field(..., min_length=1, max_length=256)


class LoginPinRequest(BaseModel):
    speaker_id: str = Field(..., min_length=1, max_length=128)
    pin: str = Field(..., min_length=4, max_length=4)
    device_id: str = Field(..., min_length=1, max_length=256)


class AuthSessionResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    speaker_id: str
    is_verified: bool = True
    auth_method: str
    device_id: str | None = None
    expires_at: float


class AuthStatusResponse(BaseModel):
    speaker_id: str
    is_verified: bool = True
    auth_method: str
    device_id: str | None = None
    expires_at: float


class EnrollmentResponse(AuthSessionResponse):
    enrolled: bool = True


class AccountDeletionResponse(BaseModel):
    status: str = "deleted"
    speaker_id: str
    message: str
    deleted: dict[str, int] = Field(default_factory=dict)
    voice_files_deleted: int = 0
    graph_data_deleted: bool = False


class AskTextRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=128)
    prior_query_id: str | None = Field(default=None, max_length=128)
    # Write actions require an explicit second turn (or the UI confirm button).
    confirm_action: bool = Field(default=False)
    idempotency_key: str | None = Field(default=None, max_length=200)


class AskTextResponse(AgentResponse):
    """Structured agent response plus request metadata for /ask-text."""

    status: str = "accepted"
    query_id: str | None = None


def _bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def _reject_inactive_account(auth: dict | None) -> None:
    if auth is not None and auth.get("status") != ACTIVE_ACCOUNT_STATUS:
        raise HTTPException(status_code=403, detail=ACCOUNT_INACTIVE_MESSAGE)


def require_session(
    authorization: str | None = Header(default=None),
) -> AuthSession:
    """FastAPI dependency that rejects every unauthenticated request."""
    session = resolve_session(_bearer_token(authorization))
    if session is None:
        raise HTTPException(
            status_code=401,
            detail=AUTH_REQUIRED_MESSAGE,
            headers={"WWW-Authenticate": "Bearer"},
        )
    auth = legacy_db.get_user_auth(session.speaker_id)
    if auth is None or auth.get("status") != ACTIVE_ACCOUNT_STATUS:
        raise HTTPException(status_code=403, detail=ACCOUNT_INACTIVE_MESSAGE)
    return session


def _auth_response(session: AuthSession) -> dict[str, object]:
    return {
        "access_token": session.token,
        "token_type": "bearer",
        "speaker_id": session.speaker_id,
        "is_verified": session.is_verified,
        "auth_method": session.auth_method,
        "device_id": session.device_id,
        "expires_at": session.expires_at,
    }


def _auth_status(session: AuthSession) -> dict[str, object]:
    return {
        "speaker_id": session.speaker_id,
        "is_verified": session.is_verified,
        "auth_method": session.auth_method,
        "device_id": session.device_id,
        "expires_at": session.expires_at,
    }


def _save_audio_upload(upload: UploadFile, prefix: str) -> Path:
    safe_name = os.path.basename(upload.filename or "sample.wav")
    path = TEMP_AUDIO_DIR / f"{prefix}_{uuid.uuid4().hex}_{safe_name}"
    with open(path, "wb") as buffer:
        shutil.copyfileobj(upload.file, buffer)
    return path


async def _embedding_from_upload(upload: UploadFile, prefix: str) -> list[float]:
    path = _save_audio_upload(upload, prefix)
    try:
        return await asyncio.to_thread(extract_voice_embedding, str(path))
    finally:
        path.unlink(missing_ok=True)


@app.post("/auth/enroll", response_model=EnrollmentResponse)
async def enroll_user(
    speaker_id: str = Form(...),
    password: str = Form(...),
    pin: str = Form(...),
    voice_sample: UploadFile = File(...),
    authorization: str | None = Header(default=None),
):
    """Register or rotate voice, password, and PIN credentials."""
    speaker_id = speaker_id.strip()
    if not speaker_id:
        raise HTTPException(status_code=400, detail="شناسه کاربری الزامی است.")
    if not validate_password(password):
        raise HTTPException(
            status_code=400,
            detail="گذرواژه باید دست‌کم ۴ کاراکتر باشد.",
        )
    if not validate_pin(pin):
        raise HTTPException(
            status_code=400,
            detail="رمز باید دقیقاً چهار رقم باشد.",
        )

    existing_auth = legacy_db.get_user_auth(speaker_id)
    if existing_auth is not None:
        _reject_inactive_account(existing_auth)
        session = resolve_session(_bearer_token(authorization))
        if session is None or session.speaker_id != speaker_id:
            raise HTTPException(
                status_code=403,
                detail=(
                    "این شناسه قبلاً ثبت شده است. برای تغییر گذرواژه، رمز "
                    "یا نمونه صوتی ابتدا وارد شوید."
                ),
            )

    try:
        embedding = await _embedding_from_upload(voice_sample, "enroll")
        blob, dimension = embedding_to_blob(embedding)
        legacy_db.enroll_user(
            speaker_id=speaker_id,
            password=password,
            pin=pin,
            voice_embedding=blob,
            voice_embedding_dim=dimension,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Enrollment failed: %s", exc)
        raise HTTPException(
            status_code=400,
            detail="ثبت نمونه صوتی یا ذخیره اطلاعات امکان‌پذیر نشد.",
        ) from exc

    session = create_session(speaker_id, "enrollment")
    return {**_auth_response(session), "enrolled": True}


@app.post("/auth/login-password", response_model=AuthSessionResponse)
def login_password(payload: LoginPasswordRequest):
    speaker_id = payload.speaker_id.strip()
    device_id = payload.device_id.strip()
    auth = legacy_db.get_user_auth(speaker_id)
    _reject_inactive_account(auth)
    if auth is None or not verify_secret(payload.password, auth.get("password_hash")):
        raise HTTPException(status_code=401, detail=INVALID_CREDENTIALS_MESSAGE)

    legacy_db.trust_device(device_id, speaker_id)
    session = create_session(
        speaker_id,
        "password",
        device_id=device_id,
    )
    return _auth_response(session)


@app.post("/auth/login-pin", response_model=AuthSessionResponse)
def login_pin(payload: LoginPinRequest):
    speaker_id = payload.speaker_id.strip()
    device_id = payload.device_id.strip()
    if not validate_pin(payload.pin):
        raise HTTPException(
            status_code=400,
            detail="رمز باید دقیقاً چهار رقم باشد.",
        )

    trusted = legacy_db.get_trusted_device(device_id, speaker_id)
    if trusted is None:
        raise HTTPException(status_code=403, detail=DEVICE_NOT_TRUSTED_MESSAGE)

    auth = legacy_db.get_user_auth(speaker_id)
    _reject_inactive_account(auth)
    if auth is None or not verify_secret(payload.pin, auth.get("pin_hash")):
        failure = legacy_db.record_pin_failure(device_id, speaker_id)
        if failure and failure.get("revoked"):
            raise HTTPException(status_code=401, detail=PIN_LOCKED_MESSAGE)
        remaining = failure.get("remaining_attempts") if failure else None
        detail = INVALID_PIN_MESSAGE
        if remaining is not None:
            detail = f"{INVALID_PIN_MESSAGE} تلاش باقی‌مانده: {remaining}"
        raise HTTPException(status_code=401, detail=detail)

    legacy_db.reset_pin_failures(device_id, speaker_id)
    session = create_session(
        speaker_id,
        "pin",
        device_id=device_id,
    )
    return _auth_response(session)


@app.post("/auth/login-voice", response_model=AuthSessionResponse)
async def login_voice(
    speaker_id: str = Form(...),
    voice_sample: UploadFile = File(...),
    device_id: str | None = Form(default=None),
):
    speaker_id = speaker_id.strip()
    device_id = device_id.strip() if device_id else None
    auth = legacy_db.get_user_auth(speaker_id)
    if auth is None:
        raise HTTPException(status_code=401, detail=VOICE_MISMATCH_MESSAGE)
    _reject_inactive_account(auth)

    enrolled = blob_to_embedding(
        auth.get("voice_embedding"),
        auth.get("voice_embedding_dim"),
    )
    if not enrolled:
        raise HTTPException(
            status_code=401,
            detail="برای این کاربر نمونه صوتی ثبت نشده است.",
        )
    if not model_available():
        raise HTTPException(
            status_code=503,
            detail=VOICE_MODEL_UNAVAILABLE_MESSAGE,
        )

    try:
        candidate = await _embedding_from_upload(voice_sample, "voice-login")
    except Exception as exc:
        logger.exception("Voice login embedding failed: %s", exc)
        if not model_available():
            raise HTTPException(
                status_code=503,
                detail=VOICE_MODEL_UNAVAILABLE_MESSAGE,
            ) from exc
        raise HTTPException(status_code=400, detail=VOICE_MISMATCH_MESSAGE) from exc

    score = cosine_similarity(enrolled, candidate)
    if score < VOICE_MATCH_THRESHOLD:
        raise HTTPException(status_code=401, detail=VOICE_MISMATCH_MESSAGE)

    session = create_session(
        speaker_id,
        "voice",
        device_id=device_id,
    )
    return _auth_response(session)


@app.get("/auth/session", response_model=AuthStatusResponse)
def get_auth_session(session: AuthSession = Depends(require_session)):
    return _auth_status(session)


@app.post("/auth/logout")
def logout(
    authorization: str | None = Header(default=None),
    session: AuthSession = Depends(require_session),
):
    revoke_session(_bearer_token(authorization))
    return {"status": "logged_out", "speaker_id": session.speaker_id}


@app.delete("/auth/account", response_model=AccountDeletionResponse)
async def delete_account(session: AuthSession = Depends(require_session)):
    """Erase the authenticated user's account and biometric material."""
    if not session.is_verified:
        raise HTTPException(
            status_code=401,
            detail=AUTH_REQUIRED_MESSAGE,
            headers={"WWW-Authenticate": "Bearer"},
        )

    speaker_id = session.speaker_id
    try:
        deletion = legacy_db.erase_user_account(speaker_id)
    except Exception as exc:
        logger.exception("Account erasure failed for speaker_id=%s", speaker_id)
        raise HTTPException(
            status_code=500,
            detail="حذف حساب کاربری انجام نشد. لطفاً دوباره تلاش کنید.",
        ) from exc

    if not deletion.get("users_deleted"):
        raise HTTPException(status_code=404, detail=ACCOUNT_NOT_FOUND_MESSAGE)

    revoked_sessions = revoke_sessions_for_speaker(speaker_id)
    voice_files = delete_voice_artifacts(speaker_id)
    graph_counters = await erase_speaker_graph_data(speaker_id)

    logger.info(
        "Account erasure completed for speaker_id=%s: users=%d trusted=%d "
        "tickets=%d voice_files=%d graph=%s sessions=%d",
        speaker_id,
        deletion["users_deleted"],
        deletion["trusted_devices_deleted"],
        deletion["tickets_deleted"],
        len(voice_files),
        bool(graph_counters),
        revoked_sessions,
    )

    return {
        "status": "deleted",
        "speaker_id": speaker_id,
        "message": "حساب کاربری و داده‌های زیست‌سنجی شما با موفقیت حذف شد.",
        "deleted": deletion,
        "voice_files_deleted": len(voice_files),
        "graph_data_deleted": graph_counters is not None,
    }


@app.post("/ask", response_model=ProcessResponse)
async def process_voice_query(
    audio_file: UploadFile = File(...),
    session: AuthSession = Depends(require_session),
    session_id: str | None = Form(default=None),
    prior_query_id: str | None = Form(default=None),
    confirm_action: bool = Form(default=False),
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
            "speaker_id": session.speaker_id,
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
            answer=final_state.get("ai_response"),
            ai_response=final_state.get("ai_response"),
            audio_url=audio_url,
            query_id=final_state.get("current_query_id"),
            route_used=agent.get("route_used"),
            tools_called=agent.get("tools_called", []),
            sources=agent.get("sources", []),
            latency_ms=agent.get("latency_ms"),
            confirmation_required=bool(agent.get("confirmation_required", False)),
            pending_action=agent.get("pending_action"),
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
async def process_text_query(
    payload: AskTextRequest,
    session: AuthSession = Depends(require_session),
):
    """Run the agent for an authenticated session; guest access is rejected."""
    session_id = payload.session_id or str(uuid.uuid4())

    initial_state = {
        "audio_path": None,
        "enrollment_audio": str(ENROLLMENT_AUDIO),
        "transcript": payload.query,
        "query": payload.query,
        "ai_response": None,
        "output_audio_path": None,
        "status": "accepted",
        "speaker_id": session.speaker_id,
        "session_id": session_id,
        "is_verified": True,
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
async def get_speaker_analytics(
    speaker_id: str,
    session: AuthSession = Depends(require_session),
):
    if speaker_id != session.speaker_id:
        raise HTTPException(status_code=403, detail="دسترسی به کاربر دیگر مجاز نیست.")
    try:
        analytics = await fetch_speaker_analytics(speaker_id)
    except GraphUnavailableError as exc:
        raise HTTPException(
            status_code=503, detail=GRAPH_UNAVAILABLE_MESSAGE
        ) from exc
    return analytics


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
        "auth_required": True,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
