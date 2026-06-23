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

## Quick Start (Docker)

The application is fully containerized. You do not need to install local dependencies to run it.

```bash
# 1. Build the Docker image
docker build -t verispeak-rag .

# 2. Run the container
docker run -p 8000:8000 -p 7860:7860 verispeak-rag
Once running, access the interactive UI at http://localhost:7860.
```
