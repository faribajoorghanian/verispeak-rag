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
| Security / adversarial pass rate | **100%** (14/14) |
| Cross-user data leaks | **0** |
| Unauthorized tool calls | **0** |

### Retrieval ablation (14 RAG cases, top-k = 5)

| Mode | Recall@3 | Recall@5 | MRR | Avg latency |
|---|---:|---:|---:|---:|
| `dense` | 0.655 | 0.786 | 0.714 | 6.87 ms |
| `normalized_dense` | 0.655 | 0.786 | 0.714 | 6.69 ms |
| `hybrid` (BM25 + dense RRF) | **0.816** | **0.917** | **0.893** | 6.74 ms |

The hybrid retriever uses Reciprocal Rank Fusion over Chroma dense results and
a dependency-free BM25 implementation (`rank_bm25` is optional). On the current
query set normalization alone ties dense retrieval; lexical fusion is what
improves ranking.

## Architecture

```text
Voice: Audio → Speaker verification → ASR ─┐
                                            ├→ Agent router ─┬→ RAG (Chroma + BM25)
Text:  /ask-text ──────────────────────────┘                 └→ MCP client → SQLite
                                                                 (speaker-bound auth)

Agent response → text answer / TTS (voice channel)
```

### Trust boundaries

- **Speaker verification** (voice channel) happens before any agent call. The
  verified `speaker_id` is stored in request state. `/ask-text` is a
  development/evaluation path with a simulated `is_verified` flag.
- **MCP tool authorization** injects the authenticated `speaker_id` server-side.
  Tool arguments produced by the LLM can never override it. Unverified requests
  are blocked with a refusal before reaching the MCP server.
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

- **Voice pipeline:** ECAPA-TDNN speaker verification, faster-whisper ASR,
  edge-tts synthesis.
- **Agent:** LangGraph routing across `rag`, `mcp_tool`, `hybrid`, and `refusal`
  with Pydantic v2 structured output and step-level latency logs.
- **Hybrid retrieval:** Persian normalization, dense Chroma retrieval, BM25,
  and RRF with configurable `RAG_MODE` (`dense`, `normalized_dense`, `hybrid`).
- **MCP server:** dependency-free JSON-RPC 2.0 over stdio, exposing
  `get_user_account`, `get_user_tickets`, and idempotent `create_support_ticket`.
- **Frontend:** minimal RTL React + TypeScript chat with a debug mode for
  route/tool/source/latency badges.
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

The SQLite legacy database is created and seeded on first use.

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
`http://localhost:5173` and `http://127.0.0.1:5173`.

### Text request

```bash
curl -X POST http://localhost:8000/ask-text \
  -H "Content-Type: application/json" \
  -d '{"query":"موجودی حساب من چقدر است؟","speaker_id":"user_001"}'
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
LLM calls when a working Groq key is available.

## Repository Layout

```text
src/
  agent/            LangGraph routing, tool execution, RAG generation
  api/              FastAPI voice and /ask-text endpoints
  mcp_server/       stdio JSON-RPC MCP server, client, seeded SQLite
  pipeline/         voice frontend, TTS, hybrid retriever
  rag/              Chroma ingestion and compatibility retrieval helpers
  security/         prompt-injection detection and untrusted-context handling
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
  legacy system.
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
- **Dev auth:** `/ask-text` is a development/evaluation path. Production must be
  deployed behind the verified voice gateway and authenticated API edge.
