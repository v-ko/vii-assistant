"""Screen-share access control and screenshot capture for chat + MCP agents."""

from __future__ import annotations

import asyncio
import hmac
import logging
import secrets
from base64 import b64encode
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from PIL import Image
from sivkit.storage.blob_store import BlobStore

log = logging.getLogger(__name__)

MAX_MCP_SCREENSHOT_WIDTH = 3840
MIN_MCP_SCREENSHOT_WIDTH = 320
DEFAULT_MCP_SCREENSHOT_WIDTH = 1920
DEFAULT_CHAT_SCREENSHOT_WIDTH = 1600


@dataclass(frozen=True)
class CapturedImage:
    data: bytes
    mime: str
    width: int
    height: int
    screen_name: str


@dataclass(frozen=True)
class ScreenShareState:
    enabled: bool
    screen_name: str
    access_code: str


CaptureFn = Callable[[str, int], Awaitable[CapturedImage]]
StateListener = Callable[[ScreenShareState], None]
DesktopEventSender = Callable[[str, dict[str, Any]], Awaitable[None]]


def _generate_access_code() -> str:
    # Compact, easy-to-paste token (~96 bits of entropy).
    return f"vii-scr-{secrets.token_urlsafe(12)}"


async def default_capture_screen(screen_name: str, max_width: int) -> CapturedImage:
    """Capture the requested monitor via Qt/portal and encode as PNG (or JPEG if large)."""
    from assistant.utils.capture_utils import grab_screen
    from assistant.utils.image_utils import qpixmap_to_pil
    from assistant.utils.misc import get_screen_by_name

    screen = get_screen_by_name(screen_name) if screen_name else None
    if screen is None:
        from PySide6.QtGui import QGuiApplication

        screen = QGuiApplication.primaryScreen()
    if screen is None:
        raise RuntimeError("No display screen available for capture")

    actual_name = screen.name()
    pixmap = await grab_screen(screen)
    if pixmap is None or pixmap.isNull():
        raise RuntimeError(f"Failed to capture screenshot from screen {actual_name!r}")

    pil = qpixmap_to_pil(pixmap)
    width, height = pil.size
    if max_width > 0 and width > max_width:
        scale = max_width / float(width)
        new_h = max(1, round(height * scale))
        pil = pil.resize((max_width, new_h), Image.Resampling.LANCZOS)
        width, height = pil.size

    buf = BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return CapturedImage(
        data=buf.getvalue(),
        mime="image/png",
        width=width,
        height=height,
        screen_name=actual_name,
    )


class ScreenShareService:
    """Owns the active screen-share access code, screenshot capture, and desktop event broadcast."""

    def __init__(
        self,
        *,
        capture_fn: CaptureFn | None = None,
        initial_screen: str = "",
    ) -> None:
        self._capture_fn: CaptureFn = capture_fn or default_capture_screen
        self._enabled: bool = False
        self._screen_name: str = initial_screen
        self._access_code: str = ""
        self._state_listeners: set[StateListener] = set()
        self._desktop_senders: dict[str, DesktopEventSender] = {}

    @property
    def state(self) -> ScreenShareState:
        return ScreenShareState(
            enabled=self._enabled,
            screen_name=self._screen_name,
            access_code=self._access_code,
        )

    def add_state_listener(self, listener: StateListener) -> Callable[[], None]:
        self._state_listeners.add(listener)
        return lambda: self._state_listeners.discard(listener)

    def _emit_state(self) -> None:
        snap = self.state
        for listener in list(self._state_listeners):
            try:
                listener(snap)
            except Exception:  # noqa: BLE001
                log.exception("ScreenShareService state listener failed")

    # ── Grant lifecycle ──────────────────────────────────────────

    def set_screen(self, screen_name: str) -> ScreenShareState:
        if screen_name != self._screen_name:
            self._screen_name = screen_name
            self._emit_state()
        return self.state

    def enable(self, screen_name: str | None = None) -> ScreenShareState:
        if screen_name is not None:
            self._screen_name = screen_name
        if not self._access_code:
            self._access_code = _generate_access_code()
        self._enabled = True
        self._emit_state()
        return self.state

    def rotate_code(self) -> ScreenShareState:
        self._access_code = _generate_access_code()
        self._enabled = True
        self._emit_state()
        return self.state

    def revoke(self) -> ScreenShareState:
        self._enabled = False
        self._access_code = ""
        self._emit_state()
        return self.state

    def validate_code(self, code: str) -> bool:
        if not self._enabled or not self._access_code or not isinstance(code, str):
            return False
        candidate = code.strip()
        if not candidate:
            return False
        return hmac.compare_digest(
            candidate.encode("utf-8"), self._access_code.encode("utf-8")
        )

    def agent_prompt_snippet(self) -> str:
        if not self._enabled or not self._access_code:
            return ""
        screen_part = f" ({self._screen_name})" if self._screen_name else ""
        return (
            f"You have live screen access{screen_part} via the `vii_get_screenshot` "
            f'MCP tool using access_code="{self._access_code}".'
        )

    # ── Desktop web-app event fan-out (for one-shot chat staging) ──

    def register_desktop_sender(self, conn_id: str, sender: DesktopEventSender) -> None:
        self._desktop_senders[conn_id] = sender

    def unregister_desktop_sender(self, conn_id: str) -> None:
        self._desktop_senders.pop(conn_id, None)

    async def broadcast_desktop_event(self, event: str, params: dict[str, Any]) -> int:
        senders = list(self._desktop_senders.values())
        if not senders:
            return 0
        await asyncio.gather(
            *(sender(event, params) for sender in senders),
            return_exceptions=True,
        )
        return len(senders)

    # ── Capture entrypoints ──────────────────────────────────────

    async def capture_for_chat(
        self,
        blob_store: BlobStore,
        *,
        screen_name: str | None = None,
        max_width: int = DEFAULT_CHAT_SCREENSHOT_WIDTH,
    ) -> dict[str, Any]:
        """Capture screen, store in BlobStore, and broadcast to desktop chat composer."""
        target = screen_name if screen_name is not None else self._screen_name
        captured = await self._capture_fn(target, max_width)
        ext = "jpg" if captured.mime == "image/jpeg" else "png"
        rel_path = await asyncio.to_thread(blob_store.add, captured.data, ext)
        content_hash = blob_store.hash_for_data(captured.data)
        media_ref = {
            "hash": content_hash,
            "path": rel_path,
            "mime": captured.mime,
            "width": captured.width,
            "height": captured.height,
            "byte_size": len(captured.data),
        }
        name = f"screenshot-{captured.screen_name or 'screen'}.{ext}"
        delivered = await self.broadcast_desktop_event(
            "desktop.stage_attachment",
            {"attachment": media_ref, "name": name},
        )
        return {
            "attachment": media_ref,
            "name": name,
            "screen": captured.screen_name,
            "delivered": delivered,
        }

    async def capture_for_mcp(
        self,
        access_code: str,
        *,
        max_width: int = DEFAULT_MCP_SCREENSHOT_WIDTH,
    ) -> dict[str, Any]:
        """Validate access_code and return base64 screenshot payload for MCP."""
        if not self.validate_code(access_code):
            raise PermissionError(
                "Screen access denied: invalid, expired, or revoked access_code."
            )
        clamped = max(
            MIN_MCP_SCREENSHOT_WIDTH,
            min(MAX_MCP_SCREENSHOT_WIDTH, int(max_width)),
        )
        captured = await self._capture_fn(self._screen_name, clamped)
        return {
            "data_b64": b64encode(captured.data).decode("ascii"),
            "mime": captured.mime,
            "screen": captured.screen_name,
            "width": captured.width,
            "height": captured.height,
        }
