"""Async MCP stdio client used by the VeriSpeak LangGraph agent."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

from src.config import Config, PROJECT_ROOT
from src.mcp_server.auth import (
    MCPAuthError,
    generate_auth_secret,
    get_auth_secret,
    sign_capability_token,
)

logger = logging.getLogger(__name__)


class MCPError(RuntimeError):
    """Raised for transport/protocol failures."""


class MCPToolError(MCPError):
    """Raised when a tool returns ``isError: true``."""


class MCPClient:
    """Small asyncio JSON-RPC 2.0 client for the VeriSpeak MCP server.

    Usage::

        async with MCPClient(speaker_id="user_001") as client:
            tools = await client.list_tools()
            account = await client.call_tool_json(
                "get_user_account", {"speaker_id": "user_001"}
            )
    """

    def __init__(
        self,
        command: Optional[list[str]] = None,
        cwd: str | Path | None = None,
        timeout: float | None = None,
        env: Optional[dict[str, str]] = None,
        speaker_id: Optional[str] = None,
        is_verified: bool = True,
        allowed_tools: Optional[Iterable[str]] = None,
        auth_secret: Optional[str] = None,
        token_ttl_seconds: float = 60.0,
    ) -> None:
        self.command = command or [sys.executable, "-m", "src.mcp_server.server"]
        self.cwd = Path(cwd) if cwd else PROJECT_ROOT
        self.timeout = timeout if timeout is not None else Config.MCP_SERVER_TIMEOUT
        self._env = dict(env or {})
        self.speaker_id = (
            str(speaker_id).strip() if speaker_id is not None else None
        )
        self.is_verified = bool(is_verified)
        self.allowed_tools = (
            tuple(sorted({str(tool).strip() for tool in allowed_tools if str(tool).strip()}))
            if allowed_tools is not None
            else None
        )
        self.token_ttl_seconds = max(0.001, float(token_ttl_seconds))
        resolved_secret = (
            auth_secret
            or self._env.get("MCP_AUTH_SECRET")
            or get_auth_secret()
        )
        self._auth_secret = (
            str(resolved_secret).strip()
            if resolved_secret and str(resolved_secret).strip()
            else generate_auth_secret()
        )
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._lock = asyncio.Lock()
        self._next_id = 0
        self._stderr_task: Optional[asyncio.Task] = None
        self._stderr_lines: list[str] = []
        self._initialized = False

    async def __aenter__(self) -> "MCPClient":
        await self.start()
        try:
            await self.initialize()
        except Exception:
            await self.stop()
            raise
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.stop()

    async def start(self) -> None:
        if self._proc is not None:
            return

        env = os.environ.copy()
        env.update(self._env)
        env["MCP_AUTH_SECRET"] = self._auth_secret
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        root = str(self.cwd)
        python_path = env.get("PYTHONPATH", "")
        entries = [entry for entry in python_path.split(os.pathsep) if entry]
        if root not in entries:
            env["PYTHONPATH"] = os.pathsep.join([root, *entries])

        self._proc = await asyncio.create_subprocess_exec(
            *self.command,
            cwd=root,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return
        while True:
            line = await self._proc.stderr.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                self._stderr_lines.append(text)
                if len(self._stderr_lines) > 100:
                    self._stderr_lines = self._stderr_lines[-100:]
                logger.debug("mcp stderr: %s", text)

    async def _write(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise MCPError("MCP server process is not running")
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            self._proc.stdin.write(data)
            await self._proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise MCPError(f"MCP server stdin closed: {exc}") from exc

    async def _notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        async with self._lock:
            await self._write(
                {
                    "jsonrpc": "2.0",
                    "method": method,
                    "params": params or {},
                }
            )

    async def _request(
        self, method: str, params: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise MCPError("MCP server process is not running")

        async with self._lock:
            self._next_id += 1
            request_id = self._next_id
            await self._write(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": method,
                    "params": params or {},
                }
            )

            while True:
                try:
                    line = await asyncio.wait_for(
                        self._proc.stdout.readline(), timeout=self.timeout
                    )
                except asyncio.TimeoutError as exc:
                    raise MCPError(
                        f"Timed out after {self.timeout}s waiting for '{method}'"
                    ) from exc

                if not line:
                    stderr_tail = "\n".join(self._stderr_lines[-10:])
                    detail = f" MCP stderr tail:\n{stderr_tail}" if stderr_tail else ""
                    raise MCPError(f"MCP server closed stdout.{detail}")

                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue

                try:
                    message = json.loads(text)
                except json.JSONDecodeError:
                    logger.warning("Ignoring non-JSON MCP stdout line: %s", text[:300])
                    continue

                if message.get("id") != request_id:
                    # Notifications or unrelated messages.
                    continue

                if "error" in message:
                    error = message.get("error") or {}
                    raise MCPError(
                        f"{error.get('message', 'MCP error')} "
                        f"(code {error.get('code', 'unknown')})"
                    )

                result = message.get("result")
                return result if isinstance(result, dict) else {}

    async def initialize(self) -> dict[str, Any]:
        result = await self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "verispeak-agent",
                    "version": "1.0.0",
                },
            },
        )
        await self._notify("notifications/initialized")
        self._initialized = True
        return result

    async def list_tools(self) -> list[dict[str, Any]]:
        result = await self._request("tools/list")
        tools = result.get("tools", [])
        return tools if isinstance(tools, list) else []

    async def call_tool(
        self, name: str, arguments: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        tool_arguments = dict(arguments or {})
        bound_speaker_id = self.speaker_id
        if not bound_speaker_id:
            candidate = tool_arguments.get("speaker_id")
            if isinstance(candidate, str) and candidate.strip():
                bound_speaker_id = candidate.strip()
        if not bound_speaker_id:
            raise MCPError(
                "MCPClient requires a speaker_id for authenticated tool calls"
            )
        try:
            token = sign_capability_token(
                self._auth_secret,
                bound_speaker_id,
                self.is_verified,
                allowed_tools=self.allowed_tools,
                ttl_seconds=self.token_ttl_seconds,
            )
        except MCPAuthError as exc:
            raise MCPError(f"Failed to sign MCP capability token: {exc}") from exc
        result = await self._request(
            "tools/call",
            {
                "name": name,
                "arguments": tool_arguments,
                "_meta": {"mcp_auth": token},
            },
        )
        if result.get("isError"):
            raise MCPToolError(self._content_text(result) or f"Tool '{name}' failed")
        return result

    async def call_tool_json(
        self, name: str, arguments: Optional[dict[str, Any]] = None
    ) -> Any:
        result = await self.call_tool(name, arguments)
        text = self._content_text(result)
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text}

    @staticmethod
    def _content_text(result: dict[str, Any]) -> str:
        parts: list[str] = []
        for item in result.get("content", []) or []:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part)

    async def stop(self) -> None:
        proc = self._proc
        self._proc = None
        self._initialized = False

        if proc is not None:
            if proc.stdin is not None and not proc.stdin.is_closing():
                try:
                    proc.stdin.close()
                    await proc.stdin.wait_closed()
                except (BrokenPipeError, ConnectionResetError, RuntimeError):
                    pass

            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()

        if self._stderr_task is not None:
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except (asyncio.CancelledError, Exception):
                pass
            self._stderr_task = None


async def list_mcp_tools(**client_kwargs: Any) -> list[dict[str, Any]]:
    """Discover tools using a short-lived client connection."""
    async with MCPClient(**client_kwargs) as client:
        return await client.list_tools()


async def call_mcp_tool(
    name: str,
    arguments: Optional[dict[str, Any]] = None,
    **client_kwargs: Any,
) -> Any:
    """Call a tool using a short-lived client connection."""
    async with MCPClient(**client_kwargs) as client:
        return await client.call_tool_json(name, arguments)
