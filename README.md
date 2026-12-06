# VeriSpeak RAG: Secure Persian Speech-to-Speech Assistant

VeriSpeak is an end-to-end, production-grade conversational AI pipeline designed for the Persian language. It integrates a Zero-Trust biometric authentication system with a Retrieval-Augmented Generation (RAG) backend to provide secure, hallucination-free, and context-aware voice responses.

## Key Features

* **Biometric Voice Authentication:** Zero-trust entry gate using `speechbrain` (ECAPA-TDNN) optimized with ONNX Runtime for ultra-low latency inference (~0.3s).
* **Speech-to-Text (STT):** High-accuracy Persian transcription powered by `faster-whisper`.
* **RAG Engine:** Grounded knowledge retrieval using `ChromaDB` and `sentence-transformers`, coupled with LLM inference via Groq API.
* **Text-to-Speech (TTS):** Natural Persian voice synthesis utilizing `edge-tts`.
* **Production-Ready API:** Asynchronous REST backend built with `FastAPI` and `uvicorn`.
* **Live UI Demonstration:** Interactive frontend built with `Gradio` for real-time microphone testing.
* **MLOps & CI/CD:** Fully containerized using Docker, with automated build testing via GitHub Actions.

## Architecture

The system follows a strict pipeline:
1. **Frontend:** Captures user audio via the Gradio interface.
2. **Security Layer:** Extracts speaker embeddings and computes cosine similarity against a master enrollment vector. Rejects unauthorized voices instantly.
3. **Transcription:** Converts authenticated audio to Persian text.
4. **Information Retrieval:** Queries the local vector database for relevant context.
5. **Generation:** Synthesizes a factual response using Groq's accelerated LLMs.
6. **Voice Synthesis:** Converts the AI's text response back into high-quality Persian audio.

## Agentic Routing, MCP Tools, and Text Mode

Phase 1 upgrades the pipeline from a fixed RAG chain to a routed LangGraph agent:

* **`POST /ask-text`** — accepts `{ "query", "speaker_id", "session_id" }` and runs the agent directly, bypassing voice authentication, STT, and TTS. This is the recommended development/evaluation path.
* **Agentic routing** — chooses between ChromaDB RAG for policy/FAQ questions, MCP tools for account/ticket operations, a hybrid of both, or a polite refusal for out-of-scope requests.
* **MCP server** — `src/mcp_server/server.py` implements JSON-RPC 2.0 `tools/list` and `tools/call` over stdio. It exposes `get_user_account`, `get_user_tickets`, and `create_support_ticket` backed by the seeded SQLite database at `data/legacy_system.db`.
* **Async MCP client** — `src/mcp_server/client.py` is used by the agent to discover and call tools.
* **Structured output** — every agent response is validated by the Pydantic v2 `AgentResponse` schema (`answer`, `route_used`, `tools_called`, `sources`, `latency_ms`).
* **Observability** — each step emits structured JSON timing logs. Langfuse tracing is enabled automatically when `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` are set and the `langfuse` package is installed.

### Environment

Copy `.env.example` to `.env`. `GROQ_API_KEY` is required only when an LLM-backed answer is actually requested; account/ticket tools and RAG retrieval work without it (with an offline fallback answer).

### Smoke test

```bash
C:\Users\FARIBA\anaconda3\envs\verispeak\python.exe scripts/test_phase1.py
```

### Example text request

```bash
curl -X POST http://localhost:8000/ask-text \
  -H "Content-Type: application/json" \
  -d '{"query":"موجودی حساب من چقدر است؟","speaker_id":"user_001"}'
```

## Quick Start (Docker)

The application is fully containerized. You do not need to install local dependencies to run it.

```bash
# 1. Build the Docker image
docker build -t verispeak-rag .

# 2. Run the container
docker run -p 8000:8000 -p 7860:7860 verispeak-rag
Once running, access the interactive UI at http://localhost:7860.
```
