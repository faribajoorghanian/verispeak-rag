"""Authentication primitives for VeriSpeak.

This module keeps password/PIN hashing, session tokens, and vector similarity
helpers independent from FastAPI and SQLite so they can be reused by the API,
tests, and evaluation scripts.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import math
import re
import secrets
import time
from dataclasses import dataclass

PBKDF2_ITERATIONS = 260_000
PBKDF2_ALGORITHM = "sha256"
SESSION_TTL_SECONDS = 8 * 60 * 60
VOICE_MATCH_THRESHOLD = 0.25
ACTIVE_ACCOUNT_STATUS = "active"

PIN_PATTERN = re.compile(r"^[0-9]{4}$")

_SESSIONS: dict[str, "AuthSession"] = {}


@dataclass(frozen=True)
class AuthSession:
    token: str
    speaker_id: str
    auth_method: str
    device_id: str | None
    created_at: float
    expires_at: float

    @property
    def is_verified(self) -> bool:
        return True


def validate_password(password: str) -> bool:
    """Return True when a password satisfies the enrollment policy."""
    return isinstance(password, str) and len(password) >= 4


def validate_pin(pin: str) -> bool:
    """Return True only for a strict four-ASCII-digit PIN."""
    return isinstance(pin, str) and PIN_PATTERN.fullmatch(pin) is not None


def hash_secret(secret: str, *, salt: bytes | None = None) -> str:
    """Hash a password or PIN with salted PBKDF2-HMAC-SHA256."""
    if not isinstance(secret, str) or not secret:
        raise ValueError("secret must be a non-empty string")
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        PBKDF2_ALGORITHM,
        secret.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    digest_b64 = base64.b64encode(digest).decode("ascii")
    return (
        f"pbkdf2_{PBKDF2_ALGORITHM}${PBKDF2_ITERATIONS}"
        f"${salt_b64}${digest_b64}"
    )


def verify_secret(secret: str, encoded: str | None) -> bool:
    """Verify a password/PIN against an encoded PBKDF2 hash."""
    if not secret or not encoded:
        return False
    try:
        scheme, iterations_text, salt_b64, digest_b64 = encoded.split("$", 3)
        if scheme != f"pbkdf2_{PBKDF2_ALGORITHM}":
            return False
        iterations = int(iterations_text)
        if iterations < 1:
            return False
        salt = base64.b64decode(salt_b64.encode("ascii"), validate=True)
        expected = base64.b64decode(digest_b64.encode("ascii"), validate=True)
    except (ValueError, TypeError):
        return False

    actual = hashlib.pbkdf2_hmac(
        PBKDF2_ALGORITHM,
        secret.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(actual, expected)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Return cosine similarity for two non-empty embedding vectors."""
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        if not math.isfinite(a) or not math.isfinite(b):
            return 0.0
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def create_session(
    speaker_id: str,
    auth_method: str,
    device_id: str | None = None,
) -> AuthSession:
    """Create a short-lived opaque bearer token for an authenticated user."""
    now = time.time()
    session = AuthSession(
        token=secrets.token_urlsafe(32),
        speaker_id=str(speaker_id),
        auth_method=str(auth_method),
        device_id=str(device_id) if device_id else None,
        created_at=now,
        expires_at=now + SESSION_TTL_SECONDS,
    )
    _SESSIONS[session.token] = session
    return session


def resolve_session(token: str | None) -> AuthSession | None:
    """Resolve a bearer token, pruning it when expired."""
    if not token:
        return None
    session = _SESSIONS.get(token)
    if session is None:
        return None
    if session.expires_at <= time.time():
        _SESSIONS.pop(token, None)
        return None
    return session


def revoke_session(token: str | None) -> None:
    if token:
        _SESSIONS.pop(token, None)


def revoke_sessions_for_speaker(speaker_id: str) -> int:
    """Invalidate every active session for a speaker and return the count."""
    speaker_id = str(speaker_id or "")
    tokens = [
        token
        for token, session in _SESSIONS.items()
        if session.speaker_id == speaker_id
    ]
    for token in tokens:
        _SESSIONS.pop(token, None)
    return len(tokens)


def clear_sessions() -> None:
    """Clear all sessions (test helper)."""
    _SESSIONS.clear()
