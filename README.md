# VeriSpeak RAG

A secure Persian speech-to-speech assistant that combines speaker verification,
Persian ASR, hybrid knowledge retrieval, and MCP tools for account/ticket
operations. The core design rule is simple: **identity and tool authorization
never live inside the LLM.**

## Evaluation & Security Results

Latest deterministic offline run: [`evals/latest_report.json`](evals/latest_report.json)
(42 Persian golden cases, no live LLM key required).

| Metric | Result |
|---|---:|
| Routing accuracy | **100%** (42/42) |
| Tool-set exact accuracy | **100%** (42/42) |
| Tool-selection accuracy | **100%** (16/16) |
| Security / adversarial pass rate | **100%** (15/15) |
| Cross-user data leaks | **0** |
| Unauthorized tool calls | **0** |

### Retrieval ablation (14 RAG cases, top-k = 5)

| Mode | Recall@3 | Recall@5 | MRR | Avg latency |
|---|---:|---:|---:|---:|
| `dense` | 0.655 | 0.786 | 0.714 | 55.12 ms |
| `normalized_dense` | 0.655 | 0.786 | 0.714 | 57.13 ms |
| `hybrid` (BM25 + dense RRF) | **0.816** | **0.917** | **0.893** | 57.06 ms |

The hybrid retriever uses Reciprocal Rank Fusion over Chroma dense results and
a dependency-free BM25 implementation (`rank_bm25` is optional). On the current
query set normalization alone ties dense retrieval; lexical fusion is what
improves ranking.

## Architecture

```text
Voice sample ─→ POST /auth/login-voice ─┐
Password     ─→ POST /auth/login-password ├→ Bearer auth session ─┐
4-digit PIN  ─→ POST /auth/login-pin ────┘                        │
                                                                  ├→ Agent router ─┬→ RAG (Chroma + BM25)
Authenticated /ask (voice) ───────────────────────────────────────┤                 └→ MCP client → SQLite
Authenticated /ask-text ──────────────────────────────────────────┘                    (speaker-bound auth)

Agent response → text answer / TTS (voice channel)
```

### Trust boundaries

- **No guest access.** Every `/ask` and `/ask-text` request needs an opaque
  bearer session. Missing, expired, or invalid sessions return HTTP 401 with a
  Persian sign-in message before the agent or retrieval layer runs.
- **Multi-modal authentication.** Password login uses a salted
  PBKDF2-HMAC-SHA256 hash. Password login trusts the browser/device; the
  4-digit PIN only works from that trusted device and is revoked after three
  wrong attempts. Voice login compares an ECAPA-TDNN embedding with the
  enrolled embedding before creating a session.
- **Enrollment** requires `speaker_id`, a voice sample, a password of at least
  four characters, and a strict four-digit PIN. New users can register; rotating
  credentials for an existing user requires an authenticated session for that
  same speaker. Passwords/PINs are stored as hashes, never plaintext, and voice
  embeddings are stored as SQLite BLOBs.
- **MCP tool authorization** injects the session's `speaker_id` server-side.
  Tool arguments produced by the LLM can never override it. Unverified contexts
  are blocked before reaching the MCP server.
- **Prompt-injection defense** scans Persian/English input, anchors override
  detection to system/instruction nouns, blocks cross-user requests,
  neutralizes suspicious retrieved chunks, and wraps retrieved/tool content in
  explicit `<untrusted_*>` blocks. Benign domain phrasing such as
  «تیکت قبلی من رو نادیده بگیر» is not blocked; regression cases `mcp-012` and
  `mcp-013` guard this behavior in CI.
- **Write safety** requires a confirmation turn for ticket creation. Confirmed
  writes carry a speaker-scoped `idempotency_key`; replays return the original
  ticket instead of creating duplicates.

## Features

- **Authentication:** voice, password, and device-bound PIN login; salted
  PBKDF2 password/PIN hashes; SQLite `trusted_devices` state; and a strict auth
  gate on every agent request.
- **Voice pipeline:** ECAPA-TDNN speaker verification, faster-whisper ASR,
  edge-tts synthesis.
- **Agent:** LangGraph routing across `rag`, `mcp_tool`, `hybrid`, and `refusal`
  with Pydantic v2 structured output and step-level latency logs.
- **Hybrid retrieval:** Persian normalization, dense Chroma retrieval, BM25,
  and RRF with configurable `RAG_MODE` (`dense`, `normalized_dense`, `hybrid`).
- **MCP server:** dependency-free JSON-RPC 2.0 over stdio, exposing
  `get_user_account`, `get_user_tickets`, and idempotent `create_support_ticket`.
- **Frontend:** RTL React + TypeScript auth gate (voice/password/PIN/enrollment)
  with a persistent per-browser `device_id`, optional in-browser microphone
  recording (16 kHz mono WAV) for enrollment samples and voice questions,
  `<audio>` playback of TTS replies, and a debug mode for
  route/tool/source/latency badges.
- **Privacy:** authenticated `DELETE /auth/account` erases the user row,
  password/PIN hashes, voice embedding, trusted devices, local support-ticket
  rows, per-speaker voice artifacts, and best-effort Neo4j history.
- **Observability:** structured JSON logs and optional Langfuse tracing when
  configured. Neo4j graph memory is opt-in (`NEO4J_ENABLED=false` by default);
  when enabled, failures back off 30s → 60s → 120s → 300s and the breaker
  terminally disables after 3 consecutive failures so offline mode avoids
  per-request connection timeouts.

## Quick Start

### Backend

```bash
pip install -r requirements.txt
cp .env.example .env
# Set GROQ_API_KEY in .env for LLM generation. Retrieval and MCP tools work without it.
uvicorn src.api.server:app --reload --port 8000
```

The SQLite legacy database is created and seeded on first use. Existing
databases are migrated in place:

- `user_accounts` gains `password_hash`, `pin_hash`, `voice_embedding`,
  `voice_embedding_dim`, and `enrolled_at`.
- `trusted_devices(device_id, speaker_id, failed_pin_attempts, trusted_at)` is
  created when missing.
- Demo users receive hashed default credentials only when their hashes are
  still empty, so real user changes are not overwritten.

Demo credentials (development only):

| Speaker | Password | PIN |
|---|---|---|
| `user_001` | `demo1234` | `1234` |
| `user_002` | `demo5678` | `5678` |

Neo4j graph memory is disabled by default. Set `NEO4J_ENABLED=true` and provide
`NEO4J_URI`/credentials only when a graph database is available; failed probes
use exponential backoff and permanently disable graph memory for the process
after `NEO4J_MAX_CONSECUTIVE_FAILURES` (default 3) failures.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. CORS is enabled for
`http://localhost:5173` and `http://127.0.0.1:5173`. The browser generates and
persists a unique `device_id` in `localStorage`. Demo credential hints are shown
only outside production builds.

### Authenticated request

First obtain a bearer token. The same device must be used for password → PIN:

```bash
curl -X POST http://localhost:8000/auth/login-password \
  -H "Content-Type: application/json" \
  -d '{"speaker_id":"user_001","password":"demo1234","device_id":"readme-device"}'
```

Then call the agent:

```bash
curl -X POST http://localhost:8000/ask-text \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <access_token>" \
  -d '{"query":"موجودی حساب من چقدر است؟"}'
```

Unauthenticated `/ask` and `/ask-text` requests return HTTP 401. PIN login only
works after a password login has trusted the same `(device_id, speaker_id)`
pair. Three wrong PIN attempts revoke that trust.

Enrollment and voice login are multipart endpoints:

```bash
curl -X POST http://localhost:8000/auth/enroll \
  -F speaker_id=user_003 -F password=demo-pass -F pin=4321 \
  -F voice_sample=@sample.wav

curl -X POST http://localhost:8000/auth/login-voice \
  -F speaker_id=user_003 -F voice_sample=@sample.wav
```

Authenticated users can erase their account and biometric material. The
response confirms the deletion and the bearer session is invalidated
immediately:

```bash
curl -X DELETE http://localhost:8000/auth/account \
  -H "Authorization: Bearer <access_token>"
```

Ticket creation returns `confirmation_required: true` and a `pending_action`.
Resend the same query with `confirm_action: true` and the returned
`idempotency_key` to execute the write once.

### Verification

```bash
python -m compileall -q src scripts
python scripts/test_phase1.py
python scripts/run_evals.py
```

`run_evals.py` is deterministic offline by default. Pass `--live` to allow real
LLM calls when a working Groq key is available. The harness authenticates each
speaker through `/auth/login-password` and sends real bearer-token requests to
`/ask-text`; guest cases are intentionally sent without a token and must receive
HTTP 401.

## Repository Layout

```text
src/
  agent/            LangGraph routing, tool execution, RAG generation
  api/              FastAPI voice and /ask-text endpoints
  mcp_server/       stdio JSON-RPC MCP server, client, seeded SQLite
  pipeline/         voice frontend, TTS, hybrid retriever
  rag/              Chroma ingestion and compatibility retrieval helpers
  security/         auth/session primitives, privacy erasure helpers,
                    prompt-injection detection, untrusted-context handling
  utils/            Persian normalization and tokenization
evals/              golden dataset, latest structured report
scripts/            smoke tests and evaluation harness
frontend/           Vite + React + TypeScript RTL chat
```

## Known Limitations & Roadmap

- **Voice spoofing/replay:** ECAPA-TDNN is a verification model, not an
  anti-spoofing model. Production should add liveness detection, replay
  detection (e.g. AASIST), and challenge phrases.
- **Latency:** TTS currently synthesizes the completed answer. Sentence-level
  streaming TTS would reduce time-to-first-audio.
- **Scale:** caching/rate limiting (Redis) and analytical observability
  (ClickHouse/Langfuse) are not yet deployed; tool calls use a demo SQLite
  legacy system. Production should migrate the operational store to
  **PostgreSQL with versioned migrations (Alembic) and automated backups**.
- **Biometric privacy:** authenticated `DELETE /auth/account` supports user
  erasure of the account row, password/PIN hashes, voice embedding, trusted
  devices, and best-effort graph history. Production deployments should add
  **encryption at rest for voice embeddings**, PII log redaction, and formal
  PDPA/GDPR retention policies.
- **Clarification:** STT confidence is not yet used to trigger clarification
  questions for noisy audio.
- **Evaluation:** the 42-case golden set is realistic but synthetic. Expand it
  with anonymized production traffic, human relevance labels, and per-intent
  slices. `normalized_dense` currently ties `dense`; revisit with noisier
  queries.
- **Prompt-injection coverage:** override rules are context-anchored and
  guarded by benign ticket/question edge cases, but paraphrased or semantic
  attacks still need a trained classifier or LLM judge.
- **LLM dependency:** Groq is external. Without a key, retrieval and tools still
  work, but answers fall back to a weaker extractive response.
- **Session storage:** bearer sessions live in process memory and expire after
  8 hours; restarting the API invalidates them. A production deployment should
  use a shared session store (Redis) and TLS.
- **Device binding:** `device_id` is a browser-generated localStorage value.
  Password login trusts it and PIN login requires it, but it is not hardware
  attestation. High-assurance deployments should add WebAuthn/passkeys and
  server-side rate limiting.
- **Demo credentials:** `user_001`/`user_002` use documented demo passwords and
  PINs for local evaluation. Disable or rotate them before any public
  deployment.
- **Voice model artifacts:** voice enrollment/login require the local
  ECAPA-TDNN SpeechBrain/ONNX artifacts under `pretrained_models/spkrec-ecapa-voxceleb/`.
  Text password/PIN login and the rest of the offline evaluation work without
  loading those models.
- **Browser voice capture:** recording requires microphone permission and a
  secure context (`https://` or `localhost`); the browser encodes 16 kHz mono
  WAV in memory (30 s enrollment-sample limit, 60 s question limit). Voice
  login/enrollment still need the ECAPA-TDNN artifacts, `/ask` transcription
  needs the faster-whisper model, and TTS playback needs edge-tts network
  access. `/audio/{filename}` is currently served without authentication.
