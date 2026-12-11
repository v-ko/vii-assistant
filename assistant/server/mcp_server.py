"""Streamable HTTP MCP server exposing Vii voice reply and screen share tools on loopback `/mcp`."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from assistant.agents.voice_replies import VoiceReplyService

if TYPE_CHECKING:
    from assistant.services.screen_share import ScreenShareService

log = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_MCP_PROTOCOL_VERSIONS = frozenset(
    {"2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"}
)

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "vii_voice_reply",
        "description": (
            "Speak a concise verbal reply to the user's phone for a specific agent session. "
            "If the user is currently viewing that session, it plays live immediately; "
            "otherwise it sends a phone notification with the summary and caches the audio "
            "for instant playback when opened. Keep `speech` plain and conversational "
            "(no markdown, code blocks, or URLs); put visual details in normal chat text."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": (
                        'Session ID from the `[Vii voice call active | session_id="..."]` header '
                        "or from `vii_list_sessions` (full `t3:...` ID or unique external ID)."
                    ),
                },
                "summary": {
                    "type": "string",
                    "description": (
                        "Short 1-sentence summary shown in phone notifications and the chat card."
                    ),
                },
                "speech": {
                    "type": "string",
                    "description": (
                        "Plain spoken text to synthesize and play aloud. No markdown, lists, or code."
                    ),
                },
            },
            "required": ["session_id", "summary", "speech"],
        },
    },
    {
        "name": "vii_list_sessions",
        "description": (
            "List active Vii agent sessions with their `session_id`, `title`, `status`, "
            "and `working_directory`. Useful when you need to discover your `session_id` "
            "before calling `vii_voice_reply`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "vii_get_screenshot",
        "description": (
            "Capture a live screenshot of the screen the user explicitly shared via Vii. "
            "Requires the active `access_code` provided by the user from Vii's Share Screen menu. "
            "Returns an image content block plus screen metadata. Access fails immediately once revoked or rotated."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "access_code": {
                    "type": "string",
                    "description": "Active screen-share access code provided by the user.",
                },
                "max_width": {
                    "type": "integer",
                    "description": "Optional max image width in pixels (320-3840, default 1920).",
                },
            },
            "required": ["access_code"],
        },
    },
]


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(
    req_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _tool_text_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2)
    result: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if is_error:
        result["isError"] = True
    return result


async def _call_tool(
    service: VoiceReplyService,
    name: str,
    args: dict[str, Any],
    *,
    screen_share: ScreenShareService | None = None,
) -> dict[str, Any]:
    if name == "vii_list_sessions":
        return _tool_text_result({"sessions": service.list_sessions()})

    if name == "vii_voice_reply":
        session_id = args.get("session_id")
        summary = args.get("summary")
        speech = args.get("speech")
        if not isinstance(session_id, str) or not session_id.strip():
            return _tool_text_result(
                "session_id must be a non-empty string", is_error=True
            )
        if not isinstance(summary, str) or not summary.strip():
            return _tool_text_result(
                "summary must be a non-empty string", is_error=True
            )
        if not isinstance(speech, str) or not speech.strip():
            return _tool_text_result("speech must be a non-empty string", is_error=True)
        result = await service.create_voice_reply(
            session_id=session_id,
            summary=summary,
            speech=speech,
        )
        return _tool_text_result(result)

    if name == "vii_get_screenshot":
        if screen_share is None:
            return _tool_text_result(
                "Screen share service is not available.", is_error=True
            )
        access_code = args.get("access_code")
        if not isinstance(access_code, str) or not access_code.strip():
            return _tool_text_result(
                "access_code must be a non-empty string", is_error=True
            )
        raw_max_width = args.get("max_width", 1920)
        if isinstance(raw_max_width, bool) or not isinstance(raw_max_width, int):
            return _tool_text_result("max_width must be an integer", is_error=True)
        try:
            shot = await screen_share.capture_for_mcp(
                access_code, max_width=raw_max_width
            )
        except PermissionError as exc:
            return _tool_text_result(str(exc), is_error=True)
        meta = {
            "screen": shot["screen"],
            "width": shot["width"],
            "height": shot["height"],
            "mime": shot["mime"],
        }
        return {
            "content": [
                {
                    "type": "image",
                    "data": shot["data_b64"],
                    "mimeType": shot["mime"],
                },
                {
                    "type": "text",
                    "text": json.dumps(meta),
                },
            ]
        }

    raise KeyError(f"Unknown tool: {name}")


async def handle_mcp_rpc(
    body: Any,
    service: VoiceReplyService,
    *,
    screen_share: ScreenShareService | None = None,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP request; returns None for notifications."""
    if not isinstance(body, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")

    req_id = body.get("id")
    if body.get("jsonrpc") != "2.0":
        return _jsonrpc_error(req_id, -32600, "Invalid Request: jsonrpc must be '2.0'")

    method = body.get("method")
    params = body.get("params")
    if params is None:
        params = {}

    if not isinstance(method, str) or not method:
        return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method")

    # Notifications carry no id and expect no JSON-RPC response body (HTTP 202).
    if "id" not in body and method.startswith("notifications/"):
        return None

    if (
        "id" not in body
        or req_id is None
        or isinstance(req_id, bool)
        or not isinstance(req_id, (str, int))
    ):
        return _jsonrpc_error(
            None, -32600, "Invalid Request: request id must be a string or integer"
        )

    if method == "initialize":
        requested_version = (
            params.get("protocolVersion") if isinstance(params, dict) else None
        )
        negotiated_version = (
            requested_version
            if isinstance(requested_version, str)
            and requested_version in SUPPORTED_MCP_PROTOCOL_VERSIONS
            else MCP_PROTOCOL_VERSION
        )
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": negotiated_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "vii", "version": "0.1.0"},
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": MCP_TOOLS})

    if method == "tools/call":
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected object")
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(tool_name, str) or not isinstance(arguments, dict):
            return _jsonrpc_error(
                req_id,
                -32602,
                "Invalid params: expected tool name and arguments object",
            )
        try:
            result = await _call_tool(
                service, tool_name, arguments, screen_share=screen_share
            )
            return _jsonrpc_result(req_id, result)
        except KeyError as exc:
            msg = str(exc.args[0] if exc.args else exc)
            if msg.startswith("Unknown tool:"):
                return _jsonrpc_error(req_id, -32602, msg)
            return _jsonrpc_result(req_id, _tool_text_result(msg, is_error=True))
        except ValueError as exc:
            return _jsonrpc_result(req_id, _tool_text_result(str(exc), is_error=True))
        except Exception as exc:  # noqa: BLE001
            log.exception("MCP tool %s failed", tool_name)
            return _jsonrpc_result(req_id, _tool_text_result(str(exc), is_error=True))

    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")
