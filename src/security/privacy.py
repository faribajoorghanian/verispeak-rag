"""Privacy helpers for account and biometric data erasure."""

from __future__ import annotations

import re
import shutil

from src.config import ENROLLMENT_AUDIO

SAFE_SPEAKER_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
VOICE_ARTIFACT_EXTENSIONS = (
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".ogg",
    ".opus",
    ".webm",
    ".aac",
    ".npy",
    ".bin",
    ".pt",
    ".pkl",
    ".embedding",
)


def delete_voice_artifacts(speaker_id: str) -> list[str]:
    """Best-effort removal of per-speaker files under ``data/enrollment``.

    VeriSpeak stores voice embeddings in SQLite, so this only handles optional
    per-speaker audio/vector files produced by other deployment layouts. The
    shared global enrollment file is never removed.
    """
    speaker_id = str(speaker_id or "").strip()
    if not SAFE_SPEAKER_ID.fullmatch(speaker_id):
        return []

    enrollment_dir = ENROLLMENT_AUDIO.parent
    protected = ENROLLMENT_AUDIO.resolve()
    removed: list[str] = []

    candidates = [
        enrollment_dir / f"{speaker_id}{extension}"
        for extension in VOICE_ARTIFACT_EXTENSIONS
    ]
    candidates.append(enrollment_dir / speaker_id)

    for candidate in candidates:
        try:
            if candidate.resolve() == protected:
                continue
            if candidate.is_dir():
                shutil.rmtree(candidate)
                removed.append(str(candidate))
            elif candidate.is_file():
                candidate.unlink()
                removed.append(str(candidate))
        except OSError:
            # Erasure is best effort; database credentials are removed first.
            continue

    return removed
