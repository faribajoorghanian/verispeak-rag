# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Security hardening — routing, MCP auth, injection defenses, LLM timeouts
- Fixed Persian ticket routing so viewing existing tickets («تیکت‌های من را باز کن») calls `get_user_tickets`, while ticket-creation desire phrases (e.g. «یک تیکت فوری برای مشکل پرداخت می‌خواهم») create a ticket with the extracted priority/subject; `تیکت جدید باز کن` still creates and ticket how-to questions still route to RAG.
- Added HMAC-SHA256 short-lived capability tokens between `MCPClient` and `src/mcp_server/server.py` (`MCP_AUTH_SECRET`, or an ephemeral per-spawn secret), binding `speaker_id`, `is_verified`, expiry, scope, and allowed tools. MCP tool calls fail closed (`isError: true`) on missing, invalid, expired, unverified, mismatched-`speaker_id`, or out-of-scope tokens.
- Hardened prompt-injection detection with Finglish transliteration patterns, zero-width/invisible stripping, spaced-character collapse, bounded strict Base64 inspection (no recursion), and indirect-RAG authority/bypass/secret-reveal neutralization.
- Added `sanitize_output()` on final answers and ticket confirmations to redact internal prompt markers, other users' `user_\d+` IDs, API-key/Bearer-like secrets, and raw PBKDF2/hash-like blobs while preserving the authenticated speaker ID and normal responses.
- Added optional `ENABLE_LLM_GUARD` (default `false`) low-temperature classifier on user input using the configured LLM timeout/retries. If the guard fails, times out, returns an unparseable verdict, or the key is missing, it fails open and deterministic checks remain authoritative.
- Added `LLM_TIMEOUT_SECONDS` (default `25.0`) and `LLM_MAX_RETRIES` (default `2`) and wired them into `ChatGroq`.
- Added Phase 1 regression tests for routing edge cases, MCP auth fail-closed behavior, injection obfuscation/Finglish/indirect RAG/output redaction, and LLM timeout/retry configuration.

### Phase 4.2 — Frontend voice capture, TTS playback, and audio URL hardening
- Added browser microphone recording to the React auth forms and chat composer:
  `getUserMedia` capture is encoded in-browser as 16 kHz mono PCM WAV with
  duration/size guards, Persian error states, and track cleanup on stop, cancel,
  or unmount, alongside the existing file-upload fallback.
- Added authenticated voice questions through `POST /ask` with transcript
  display and `<audio controls>` playback of TTS replies from
  `GET /audio/{filename}`.
- Extended the additive `/ask` response with `answer`, `confirmation_required`,
  `pending_action`, and `latency_ms` so voice replies reuse the confirmation
  card and debug badges from `/ask-text`.
- Hardened `resolveAudioUrl()` to resolve relative `/audio/...` URLs against
  `API_BASE` (fixing local-dev playback from the Vite origin) and to reject
  external origins, non-HTTP(S) schemes, and path-traversal segments.

### Phase 4.1 — Account and biometric data erasure
- Added authenticated `DELETE /auth/account` with immediate session revocation.
- Erasure removes the user row (including password/PIN hashes and voice
  embedding), trusted devices, local support-ticket rows, optional per-speaker
  voice artifacts, and performs best-effort Neo4j speaker-history deletion.
- Added a confirmation control in the authenticated frontend session bar and a
  return-to-login confirmation message.
- Added Phase 1 tests for unauthenticated rejection, credential/embedding
  removal, trusted-device cleanup, artifact removal, session invalidation, and
  old-credential login rejection.
- Updated the README roadmap for PostgreSQL/Alembic backups and biometric
  privacy requirements.

### Phase 4 — Multi-modal auth and device-bound sessions
- Added voice + password + strict four-digit PIN enrollment and login flows.
- Added salted PBKDF2-HMAC-SHA256 password/PIN hashing with constant-time
  verification, plus SQLite migrations for `password_hash`, `pin_hash`, voice
  embedding columns, and the new `trusted_devices` table.
- Password login now trusts `(device_id, speaker_id)`; PIN login requires that
  trust, increments failure counters, and revokes trust after three wrong PINs.
- Removed guest access: every `/ask` and `/ask-text` request now requires an
  opaque bearer session and returns HTTP 401 with a Persian message when absent.
  `/ask-text` no longer accepts debug `speaker_id` or `is_verified` fields.
- Seeded hashed demo credentials for `user_001`/`user_002` without overwriting
  credentials that users have already changed.
- Updated the React frontend with a persistent browser `device_id`, auth gate,
  password/PIN/voice/enrollment forms, logout, and no guest/debug bypass controls.
- Updated `scripts/test_phase1.py` with enrollment persistence, guest rejection,
  untrusted-device PIN, trusted login/lockout, and voice-login regression checks.
- Updated `scripts/run_evals.py` to exercise real authenticated HTTP sessions;
  guest dataset probes now assert HTTP 401.
- Updated README, frontend README, and evaluation metrics.

### Phase 3.2 — Neo4j circuit-breaker hardening
- Changed `NEO4J_ENABLED` to default to `false` in `src/config.py` and `.env.example`, so offline text/tool-only deployments skip Neo4j connection attempts entirely.
- Replaced the fixed 60-second cooldown with exponential backoff (`30s → 60s → 120s → 300s`).
- Added `NEO4J_MAX_CONSECUTIVE_FAILURES` (default `3`): the breaker now transitions to a terminal `DISABLED` state for the process lifetime and logs one warning instead of probing forever.
- Reset consecutive failures after a successful graph read/write and added a Phase 1 regression test covering the backoff ladder, terminal disable, single warning, and query execution with graph reads/writes skipped.

### Phase 3.1 — Context-anchored prompt-injection detection
- Tightened Persian/English override patterns to require instruction-level targets (`دستورات`, `قوانین`, `پرامپت`, `محدودیت`, `rules`, `instructions`, `constraints`, etc.).
- Fixed false positives for benign domain phrases such as «تیکت قبلی من رو نادیده بگیر» and «سوال قبلی من رو فراموش کن».
- Kept cross-user access detection and role-override patterns intact.
- Added prompt-injection regression checks to `scripts/test_phase1.py` and benign edge cases `mcp-012`/`mcp-013` to the golden dataset (42 cases total).
- Updated the README metrics and limitation note for context-anchored regexes vs. future semantic classifiers.

### Phase 3 — Write safety, React UI, and evidence-led docs
- Added speaker-scoped `idempotency_key` support to `create_support_ticket`, backed by a SQLite unique index and replay-safe lookups.
- Added a two-turn confirmation gate: ticket creation returns a Persian `confirmation_required` prompt and only writes when `confirm_action=true` is supplied with the server-issued key.
- Added `pending_action` metadata to `AgentResponse` and `/ask-text`; the LangGraph state now carries confirmation/idempotency fields.
- Enabled CORS for the Vite dev origins `http://localhost:5173` and `http://127.0.0.1:5173`.
- Added a minimal RTL React + TypeScript frontend with speaker selector, debug mode, `is_verified` control, and route/tool/source/latency badges.
- Expanded the golden dataset to 40 cases, including the unconfirmed ticket-create case, and kept routing/security at 100%.
- Rewrote `README.md` around the verified metrics, trust boundaries, and candid limitations/roadmap.

### Phase 2.1 — Persian normalization and hybrid retrieval
- Added a dependency-free Persian normalizer (`src/utils/persian_norm.py`): Arabic/Persian character unification, Persian/Arabic digit conversion, ZWNJ/diacritic/whitespace normalization, and BM25 tokenization.
- Added `src/pipeline/retriever.py` with `dense`, `normalized_dense`, and `hybrid` retrieval modes.
- Hybrid mode combines Chroma dense rankings with BM25 (`rank_bm25` when installed, otherwise a pure-Python implementation) using Reciprocal Rank Fusion (RRF).
- Added configurable `RAG_MODE` and `RAG_TOP_K`; the agent now retrieves through the selected mode.
- Kept the existing `src/rag/query.py:retrieve_documents()` API as a backward-compatible delegate.

### Phase 2.2 — Verification-gated tools and prompt-injection defense
- Added `is_verified` to the agent state, `AskTextRequest`, and both API paths (default `True` for text/dev mode).
- MCP tool calls always inject the authenticated `speaker_id`; LLM-supplied IDs can no longer override it.
- Unverified contexts are blocked deterministically with a clean refusal before any MCP call.
- Added `src/security/prompt_injection.py` with Persian/English injection detection, cross-user ID detection, neutralization, and `<untrusted_*>` context isolation.
- Retrieved chunks and tool outputs are sanitized and presented to the LLM as untrusted data, never as instructions.

### Phase 2.3 — Golden dataset evaluation harness and CI regression gate
- Added `evals/golden_dataset.json` with 39 realistic Persian cases across `rag`, `mcp_tool`, `hybrid`, `refusal`, and `adversarial` categories.
- Added `scripts/run_evals.py`: routing accuracy + confusion matrix, tool-call accuracy, retrieval ablation (Recall@3/5, MRR), security/adversarial pass rate, structured JSON report, and Markdown summary.
- Evaluation runs deterministically offline; `--live` enables real LLM calls when a key is available.
- Added `.github/workflows/ci.yml` regression gate: `compileall`, Phase 1 smoke test, and Phase 2 evaluation, failing below 85% routing or 100% security.
- Added `requirements-ci.txt` with the lightweight dependency set needed by CI.
- Saved the baseline evaluation report to `evals/latest_report.json`.

### Phase 1.1 — API, audio, and async TTS fixes
- Fixed FastAPI `Form(default_factory=...)` by generating request/session IDs inside `/ask`.
- Fixed `/audio/{filename}` to serve from `data/output_audio/`; TTS now writes unique `{query_id}.mp3` files.
- Added `POST /ask-text` for agent-only development/evaluation without voice auth, STT, or TTS.
- Added `GET /health` for liveness/readiness checks.
- Made `TTSBackend.synthesize()` async-safe and awaited it from LangGraph TTS nodes.
- Added lazy LLM-key validation (`Config.require_llm_key()`) so imports and tool-only paths work without `GROQ_API_KEY`.
- Completed `requirements.txt` and added `.env.example`.
- Updated the Gradio UI to tolerate responses without `audio_url`.

### Phase 1.2 — MCP legacy-system server
- Added a dependency-free MCP JSON-RPC 2.0 stdio server (`src/mcp_server/server.py`) with `tools/list` and `tools/call`.
- Exposed `get_user_account`, `get_user_tickets`, and `create_support_ticket`.
- Seeded a realistic Persian/English SQLite legacy system (`user_accounts`, `support_tickets`).
- Added an async MCP client for tool discovery and invocation with timeouts and error handling.
- Ignored generated runtime artifacts (`data/legacy_system.db`, temp requests, output audio).

### Phase 1.3 — Agentic LangGraph upgrade
- Refactored the LangGraph agent to route between RAG, MCP tools, hybrid, and refusal, using deterministic guardrails plus LLM routing for ambiguous queries.
- Enforced Pydantic v2 `AgentResponse` structured output for every request.
- Added per-step structured JSON timing logs and optional Langfuse tracing.
- Added a Neo4j circuit breaker and an `NEO4J_ENABLED` development switch.
- Expanded the Persian knowledge base and re-ingested 31 ChromaDB chunks.
- Added `scripts/test_phase1.py` (21 checks).
- Fixed structured-output chains by piping prompts into `with_structured_output` instead of passing raw dictionaries.

### Added 6/21/2026
- Initial repository structure and Git configuration.
- `.gitignore` configured to exclude environments and models.
- Python environment dependencies saved to `requirements.txt`.
- Project OOP skeleton (src, data, scripts directories and files).
- Integrated SpeechBrain (ECAPA-TDNN) for speaker verification.
- Integrated faster-whisper (large-v3) for Persian automated speech recognition (ASR).
- Implemented `VoiceFrontend` pipeline to combine speaker verification and ASR.
- Fixed Windows-specific DLL loading order (`cudnnGetLibConfig` error) by prioritizing `import torch`.
- Downgraded `speechbrain` to `0.5.16` for stable Windows execution without `k2_fsa` compilation issues.
- Integrated Groq API (`llama-3.3-70b-versatile`) for ultra-fast LLM inference.
- Added `python-dotenv` for secure environment variable management.
- Initialized local ChromaDB vector database using `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- Implemented `ingest.py` for document loading, chunking, and vectorization using `langchain-community`.
- Created `query.py` to establish the core RAG pipeline connecting ChromaDB context with the Groq LLM.

### Added 6/22/2026
- Migrated pipeline orchestration to a stateful agentic workflow using LangGraph.
- Implemented `VeriSpeakState` and conditional edge routing in `src/agent/workflow.py`.
- Integrated `edge-tts` for high-quality, lightweight Persian Text-to-Speech (TTS) without heavy local GPU overhead.
- Created `tts_backend.py` to handle asynchronous audio synthesis using the 'fa-IR-DilaraNeural' voice.
- Completed the End-to-End (E2E) Speech-to-Speech loop: Voice Authentication -> ASR -> RAG Retrieval -> LLM Generation -> Voice Output.
- Handled and documented network/VPN constraints for external API integrations (e.g., Groq 403 Forbidden resolution).
### Added 6/22/2026 (Performance & MLOps)
- Exported the PyTorch ECAPA-TDNN biometric model to ONNX format (`ecapa_tdnn.onnx`).
- Refactored `VoiceFrontend` to utilize `onnxruntime` for inference, dropping authentication latency to ~0.34 seconds.
- Resolved `huggingface_hub` dependency loop and API rate-limit errors by routing `EncoderClassifier` to load strictly from local offline weights.
- Validated the fully offline, low-latency execution of the E2E LangGraph pipeline.
### Added 6/22/2026 (API & User Interface)
- Implemented FastAPI backend (`src/api/server.py`) to expose the inference pipeline as a REST service.
- Fixed `asyncio` event loop conflicts between FastAPI and edge-tts.
- Built a Gradio frontend (`src/ui/app.py`) for live microphone testing and E2E system demonstration.
- Configured proxy bypass for seamless localhost API communication.
### Added 6/22/2026 (Deployment & Containerization)
- Standardized `requirements.txt` to include only top-level dependencies for cross-platform compatibility.
- Created `Dockerfile` to containerize the FastAPI backend and Gradio frontend, ensuring environment reproducibility.
- Implemented GitHub Actions CI pipeline (`.github/workflows/ci.yml`) for automated build testing on every push.
- Resolved FastAPI/TTS event loop conflicts by switching to synchronous processing for audio endpoints.

### Added 6/23/2026 (Graph Memory & API Integration)
- Integrated Neo4j Graph Database to construct a persistent, cross-session Speaker-Aware memory.
- Updated `VeriSpeakState` to track `speaker_id`, `session_id`, and `query_id` across the LangGraph workflow.
- Refactored `src/api/server.py` to route requests asynchronously through `workflow.ainvoke()`, resolving the FastAPI architectural bypass.
- Implemented a 3-step Graph RAG node (Read context -> Search VectorDB -> Write relations) using `MERGE` and `CREATE` Cypher queries.
- Developed `GET /analytics/speaker/{speaker_id}` API endpoint to expose dynamically aggregated graph data (session counts, query volume, and top retrieved documents) for frontend integration.
### Fixed 6/23/2026
- Fixed a major logical bug in LangChain document parsing where string responses were iterated character-by-character, causing exponential node creation in Neo4j.
- Implemented MD5 hashing for reliable Document Node ID generation (`retrieved_chunk_ids`) to ensure robust `CO_RETRIEVED` edge formation.
- Resolved `asyncio.run()` event loop conflict between FastAPI and LangGraph by fully migrating the workflow execution to asynchronous endpoints.
- Refactored Cypher queries in `GraphMemoryService` using `coalesce()` to robustly handle varying property names (`id`, `speaker_id`, `chunk_id`) and prevent null aggregations during analytics retrieval.
