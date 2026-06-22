# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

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

