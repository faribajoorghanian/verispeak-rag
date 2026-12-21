"""Dependency-free MCP server exposing the VeriSpeak legacy system.

Implements JSON-RPC 2.0 over stdio:

* ``initialize`` / ``notifications/initialized``
* ``tools/list``
* ``tools/call``
* ``ping`` (plus empty resources/prompts lists for client compatibility)

Run with::

    python -m src.mcp_server.server

Protocol messages are newline-delimited JSON.  Content-Length framing is also
accepted for compatibility with clients that use LSP-style framing.  Logs are
written to stderr so stdout remains a clean protocol channel.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Callable, Optional

from src.mcp_server import legacy_db
from src.mcp_server.auth import (
    MCPAuthError,
    get_auth_secret,
    verify_capability_token,
)

SERVER_NAME = "verispeak-legacy-mcp"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"

if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # pragma: no cover - platform dependent
        pass

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("verispeak.mcp")


class JsonRpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def _tool_schema(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


TOOLS: list[dict[str, Any]] = [
    _tool_schema(
        "get_user_account",
        "Get a VeriSpeak user's account tier, status, balance, and remaining "
        "voice quota from the legacy system.",
        {
            "speaker_id": {
                "type": "string",
                "description": "Voice speaker identifier, e.g. user_001.",
            }
        },
        ["speaker_id"],
    ),
    _tool_schema(
        "get_user_tickets",
        "List open and closed support tickets for a VeriSpeak user.",
        {
            "speaker_id": {
                "type": "string",
                "description": "Voice speaker identifier, e.g. user_001.",
            },
            "status": {
                "type": "string",
                "enum": ["open", "closed"],
                "description": "Optional status filter.",
            },
        },
        ["speaker_id"],
    ),
    _tool_schema(
        "create_support_ticket",
        "Create a new support ticket for a VeriSpeak user and return its ID. "
        "Supplying the same idempotency_key twice returns the original ticket.",
        {
            "speaker_id": {
                "type": "string",
                "description": "Voice speaker identifier, e.g. user_001.",
            },
            "subject": {
                "type": "string",
                "description": "Short ticket subject.",
            },
            "priority": {
                "type": "string",
                "enum": ["low", "medium", "high", "urgent"],
                "description": "Ticket priority (default: medium).",
            },
            "idempotency_key": {
                "type": "string",
                "description": (
                    "Optional client-supplied key scoped to the speaker. "
                    "Replays return the existing ticket."
                ),
            },
        },
        ["speaker_id", "subject", "priority"],
    ),
]

TOOLS_BY_NAME = {tool["name"]: tool for tool in TOOLS}


def _require_string(arguments: dict[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{key}' must be a non-empty string")
    return value.strip()


def _text_result(payload: Any, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False, default=str),
            }
        ],
        "isError": is_error,
    }


def _tool_error(message: str) -> dict[str, Any]:
    return _text_result({"error": message}, is_error=True)


def _call_get_user_account(arguments: dict[str, Any]) -> dict[str, Any]:
    speaker_id = _require_string(arguments, "speaker_id")
    return _text_result(legacy_db.get_user_account(speaker_id))


def _call_get_user_tickets(arguments: dict[str, Any]) -> dict[str, Any]:
    speaker_id = _require_string(arguments, "speaker_id")
    status = arguments.get("status")
    if status is not None and not isinstance(status, str):
        raise ValueError("'status' must be a string when provided")
    return _text_result(legacy_db.get_user_tickets(speaker_id, status=status))


def _call_create_support_ticket(arguments: dict[str, Any]) -> dict[str, Any]:
    speaker_id = _require_string(arguments, "speaker_id")
    subject = _require_string(arguments, "subject")
    priority = arguments.get("priority", "medium")
    if not isinstance(priority, str):
        raise ValueError("'priority' must be a string")
    idempotency_key = arguments.get("idempotency_key")
    if idempotency_key is not None and not isinstance(idempotency_key, str):
        raise ValueError("'idempotency_key' must be a string when provided")
    ticket = legacy_db.create_support_ticket(
        speaker_id=speaker_id,
        subject=subject,
        priority=priority,
        idempotency_key=idempotency_key,
    )
    return _text_result(ticket)


TOOL_HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "get_user_account": _call_get_user_account,
    "get_user_tickets": _call_get_user_tickets,
    "create_support_ticket": _call_create_support_ticket,
}


def _error_response(
    request_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def _extract_capability_token(params: dict[str, Any]) -> Optional[str]:
    meta = params.get("_meta")
    if isinstance(meta, dict):
        token = meta.get("mcp_auth") or meta.get("auth_token")
        if isinstance(token, str) and token.strip():
            return token.strip()
    token = params.get("auth_token")
    if isinstance(token, str) and token.strip():
        return token.strip()
    return None


def _authorize_tool_call(
    name: str, arguments: dict[str, Any], params: dict[str, Any]
) -> Optional[str]:
    token = _extract_capability_token(params)
    if not token:
        return "Unauthorized MCP tool call: missing capability token."
    secret = get_auth_secret()
    if not secret:
        return "Unauthorized MCP tool call: MCP auth secret is not configured."
    speaker_id = arguments.get("speaker_id")
    if not isinstance(speaker_id, str) or not speaker_id.strip():
        return "Unauthorized MCP tool call: speaker_id is required."
    try:
        verify_capability_token(
            token,
            secret,
            tool_name=name,
            speaker_id=speaker_id.strip(),
        )
    except MCPAuthError as exc:
        return f"Unauthorized MCP tool call: {exc}."
    return None


def _handle_tools_call(params: dict[str, Any]) -> dict[str, Any]:
    name = params.get("name")
    if not isinstance(name, str) or not name:
        raise JsonRpcError(-32602, "Invalid params: 'name' is required")

    arguments = params.get("arguments") or {}
    if not isinstance(arguments, dict):
        raise JsonRpcError(-32602, "Invalid params: 'arguments' must be an object")

    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        raise JsonRpcError(-32602, f"Unknown tool: {name}")

    auth_error = _authorize_tool_call(name, arguments, params)
    if auth_error is not None:
        return _tool_error(auth_error)

    try:
        return handler(arguments)
    except ValueError as exc:
        return _tool_error(str(exc))
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Tool '%s' failed", name)
        return _tool_error(f"Internal tool error: {exc}")


def handle_message(message: Any) -> Optional[dict[str, Any]]:
    """Handle one JSON-RPC message. Returns None for notifications."""
    if not isinstance(message, dict):
        return _error_response(None, -32600, "Invalid Request")

    request_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}
    is_notification = "id" not in message

    if not isinstance(method, str):
        if is_notification:
            return None
        return _error_response(request_id, -32600, "Invalid Request: missing method")

    if not isinstance(params, dict):
        if is_notification:
            return None
        return _error_response(request_id, -32602, "Invalid params")

    try:
        if method == "initialize":
            result: Any = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": (
                    "VeriSpeak legacy user system. Use get_user_account, "
                    "get_user_tickets, and create_support_ticket. All "
                    "speaker_id values map to the voice biometric identity."
                ),
            }
        elif method == "notifications/initialized":
            return None
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            result = _handle_tools_call(params)
        elif method == "resources/list":
            result = {"resources": []}
        elif method == "prompts/list":
            result = {"prompts": []}
        else:
            if is_notification:
                return None
            return _error_response(
                request_id, -32601, f"Method not found: {method}"
            )
    except JsonRpcError as exc:
        if is_notification:
            return None
        return _error_response(request_id, exc.code, exc.message, exc.data)

    if is_notification:
        return None
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _read_message(stream) -> tuple[Optional[Any], bool]:
    """Read one message, supporting newline JSON and Content-Length framing."""
    line = stream.readline()
    while line and not line.strip():
        line = stream.readline()
    if not line:
        return None, False

    if line.lower().startswith(b"content-length:"):
        try:
            length = int(line.split(b":", 1)[1].strip())
        except (ValueError, IndexError) as exc:
            raise json.JSONDecodeError("Invalid Content-Length header", "", 0) from exc

        while True:
            header = stream.readline()
            if header in (b"\r\n", b"\n", b""):
                break
        body = stream.read(length)
        return json.loads(body.decode("utf-8")), True

    return json.loads(line.decode("utf-8")), False


def _write_message(stream, payload: dict[str, Any], framed: bool = False) -> None:
    data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    if framed:
        stream.write(b"Content-Length: " + str(len(data)).encode("ascii") + b"\r\n\r\n")
        stream.write(data)
    else:
        stream.write(data + b"\n")
    stream.flush()


def main() -> None:
    legacy_db.init_db()
    logger.info(
        "%s v%s ready (protocol %s, tools: %s)",
        SERVER_NAME,
        SERVER_VERSION,
        PROTOCOL_VERSION,
        ", ".join(TOOLS_BY_NAME),
    )

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        framed = False
        try:
            message, framed = _read_message(stdin)
            if message is None:
                break
            response = handle_message(message)
            if response is not None:
                _write_message(stdout, response, framed=framed)
        except json.JSONDecodeError as exc:
            _write_message(
                stdout,
                _error_response(None, -32700, "Parse error", str(exc)),
                framed=framed,
            )
        except (BrokenPipeError, KeyboardInterrupt):
            break
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Unhandled MCP server error")
            _write_message(
                stdout,
                _error_response(None, -32603, "Internal error", str(exc)),
                framed=framed,
            )

    logger.info("MCP server stopped")


if __name__ == "__main__":
    main()
