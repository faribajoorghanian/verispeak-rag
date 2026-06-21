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

### Changed

### Fixed
