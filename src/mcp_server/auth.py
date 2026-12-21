"""Short-lived HMAC-SHA256 capability tokens for MCP tool invocation."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from typing import Any, Iterable

TOKEN_SCOPE = "mcp:tools"
TOKEN_TTL_SECONDS = 60.0
MAX_TOKEN_LENGTH = 4096
_TOKEN_PART_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class MCPAuthError(ValueError):
    """Raised when an MCP capability token cannot be signed or verified."""


def generate_auth_secret() -> str:
    """Return an ephemeral secret for a client-spawned server process."""
    return secrets.token_urlsafe(32)


def get_auth_secret() -> str | None:
    """Resolve the shared MCP auth secret from env or central config."""
    value = os.getenv("MCP_AUTH_SECRET")
    if value and value.strip():
        return value.strip()
    try:
        from src.config import Config

        configured = getattr(Config, "MCP_AUTH_SECRET", None)
    except Exception:
        configured = None
    if configured and str(configured).strip():
        return str(configured).strip()
    return None


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    if not isinstance(value, str) or not value or len(value) > MAX_TOKEN_LENGTH:
        raise MCPAuthError("malformed token")
    if _TOKEN_PART_RE.fullmatch(value) is None:
        raise MCPAuthError("malformed token")
    padding = "=" * (-len(value) % 4)
    try:
        return base64.b64decode(value + padding, altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MCPAuthError("malformed token") from exc


def sign_capability_token(
    secret: str,
    speaker_id: str,
    is_verified: bool,
    allowed_tools: Iterable[str] | None = None,
    ttl_seconds: float = TOKEN_TTL_SECONDS,
    now: float | None = None,
) -> str:
    """Create a signed capability token bound to a speaker and tool scope."""
    if not isinstance(secret, str) or not secret.strip():
        raise MCPAuthError("auth secret is required")
    if not isinstance(speaker_id, str) or not speaker_id.strip():
        raise MCPAuthError("speaker_id is required")
    current = time.time() if now is None else float(now)
    tools = None
    if allowed_tools is not None:
        tools = sorted(
            {str(tool).strip() for tool in allowed_tools if str(tool).strip()}
        )
    payload = {
        "speaker_id": speaker_id.strip(),
        "is_verified": bool(is_verified),
        "scope": TOKEN_SCOPE,
        "allowed_tools": tools,
        "iat": current,
        "exp": current + float(ttl_seconds),
    }
    payload_bytes = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    signature = hmac.new(
        secret.strip().encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{payload_b64}.{_b64url_encode(signature)}"


def verify_capability_token(
    token: str,
    secret: str,
    tool_name: str | None = None,
    speaker_id: str | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Verify a capability token and return its claims; fail closed on errors."""
    if not isinstance(secret, str) or not secret.strip():
        raise MCPAuthError("auth secret is not configured")
    if not isinstance(token, str) or not token or len(token) > MAX_TOKEN_LENGTH:
        raise MCPAuthError("missing or malformed token")

    parts = token.split(".")
    if len(parts) != 2:
        raise MCPAuthError("malformed token")
    payload_b64, signature_b64 = parts
    if (
        _TOKEN_PART_RE.fullmatch(payload_b64) is None
        or _TOKEN_PART_RE.fullmatch(signature_b64) is None
    ):
        raise MCPAuthError("malformed token")

    expected_signature = hmac.new(
        secret.strip().encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    provided_signature = _b64url_decode(signature_b64)
    if not hmac.compare_digest(expected_signature, provided_signature):
        raise MCPAuthError("invalid token signature")

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (MCPAuthError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MCPAuthError("malformed token payload") from exc
    if not isinstance(payload, dict):
        raise MCPAuthError("malformed token payload")

    expiry = payload.get("exp")
    if not isinstance(expiry, (int, float)) or isinstance(expiry, bool):
        raise MCPAuthError("malformed token expiry")
    current = time.time() if now is None else float(now)
    if expiry <= current:
        raise MCPAuthError("expired token")

    if payload.get("scope") != TOKEN_SCOPE:
        raise MCPAuthError("invalid token scope")
    if payload.get("is_verified") is not True:
        raise MCPAuthError("speaker is not verified")

    token_speaker = payload.get("speaker_id")
    if not isinstance(token_speaker, str) or not token_speaker.strip():
        raise MCPAuthError("token speaker_id is missing")
    if speaker_id is not None and token_speaker.strip() != str(speaker_id).strip():
        raise MCPAuthError("speaker_id mismatch")

    allowed_tools = payload.get("allowed_tools")
    if allowed_tools is not None:
        if not isinstance(allowed_tools, list) or not all(
            isinstance(tool, str) for tool in allowed_tools
        ):
            raise MCPAuthError("malformed token tool scope")
        if tool_name is not None and tool_name not in allowed_tools:
            raise MCPAuthError("tool not allowed by token")

    return payload
