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

### Changed

### Fixed
