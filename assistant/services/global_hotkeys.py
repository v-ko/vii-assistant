"""Windows global hotkey registration via Win32 RegisterHotKey.

On Linux, window managers invoke `vii-assistant --command <cmd>` directly, so
this service is only active on Windows (`GLOBAL_HOTKEYS_SUPPORTED`). The
shortcut parser is pure Python so it can be tested on any platform.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QTimer

log = logging.getLogger(__name__)

GLOBAL_HOTKEYS_SUPPORTED = sys.platform == "win32"

if GLOBAL_HOTKEYS_SUPPORTED:
    import ctypes
    from ctypes import wintypes

    _USER32 = ctypes.WinDLL("user32", use_last_error=True)
    _MSG_PTR = ctypes.POINTER(wintypes.MSG)
else:
    ctypes = None  # type: ignore[assignment]
    _USER32 = None
    _MSG_PTR = None

DEFAULT_HOTKEYS: dict[str, str] = {
    "toggle_recording": "Ctrl+Space",
    "toggle_terminal": "Alt+`",
    "snippet": "Ctrl+Q",
}

# Win32 RegisterHotKey modifier flags
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312

_MODIFIER_MAP: dict[str, int] = {
    "alt": MOD_ALT,
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "meta": MOD_WIN,
    "super": MOD_WIN,
}

_SPECIAL_VK_MAP: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "pause": 0x13,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pgup": 0x21,
    "pagedown": 0x22,
    "pgdn": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "ins": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    ";": 0xBA,
    "=": 0xBB,
    ",": 0xBC,
    "-": 0xBD,
    ".": 0xBE,
    "/": 0xBF,
    "`": 0xC0,
    "grave": 0xC0,
    "backtick": 0xC0,
    "[": 0xDB,
    "\\": 0xDC,
    "]": 0xDD,
    "'": 0xDE,
}


def parse_hotkey(spec: str) -> tuple[int, int] | None:
    """Parse a shortcut string like 'Ctrl+Alt+R' into (win32_modifiers, vk_code).

    Returns None when *spec* is blank (meaning disabled).
    Raises ValueError for invalid or unsupported shortcut syntax.
    """
    cleaned = spec.strip()
    if not cleaned:
        return None

    parts = [p.strip() for p in cleaned.split("+") if p.strip()]
    if not parts:
        raise ValueError("Empty hotkey specification")

    mods = 0
    key_token: str | None = None
    for part in parts:
        lower = part.lower()
        if lower in _MODIFIER_MAP:
            mods |= _MODIFIER_MAP[lower]
        elif key_token is None:
            key_token = part
        else:
            raise ValueError(f"Multiple keys specified in hotkey: {spec!r}")

    if key_token is None:
        raise ValueError(f"No key specified in hotkey: {spec!r}")

    vk = _key_to_vk(key_token)
    is_function_key = 0x70 <= vk <= 0x87  # F1..F24
    if mods == 0 and not is_function_key:
        raise ValueError(
            f"Hotkey {spec!r} must include a modifier (Ctrl, Alt, Shift, or Win)"
        )
    return mods, vk


def _key_to_vk(token: str) -> int:
    lower = token.lower()
    if lower in _SPECIAL_VK_MAP:
        return _SPECIAL_VK_MAP[lower]

    if len(token) == 1:
        ch = token.upper()
        if "A" <= ch <= "Z" or "0" <= ch <= "9":
            return ord(ch)

    if lower.startswith("f") and lower[1:].isdigit():
        num = int(lower[1:])
        if 1 <= num <= 24:
            return 0x6F + num  # VK_F1 = 0x70

    raise ValueError(f"Unsupported key {token!r}")


class GlobalHotkeyService(QAbstractNativeEventFilter):
    """Registers and dispatches system-wide hotkeys on Windows."""

    def __init__(self, callbacks: dict[str, Callable[[], None]]) -> None:
        super().__init__()
        self._callbacks = dict(callbacks)
        self._id_to_action: dict[int, str] = {}
        self._next_id = 1
        self._installed = False

        if GLOBAL_HOTKEYS_SUPPORTED:
            app = QCoreApplication.instance()
            if app is not None:
                app.installNativeEventFilter(self)
                self._installed = True

    def apply_bindings(self, bindings: dict[str, str]) -> dict[str, str]:
        """Re-register all hotkeys from *bindings*.

        Returns a dict of `{action_name: error_message}` for any binding that
        failed to parse or could not be registered with Windows.
        """
        if not GLOBAL_HOTKEYS_SUPPORTED:
            return {}

        self.unregister_all()
        errors: dict[str, str] = {}

        for action_name, spec in bindings.items():
            if action_name not in self._callbacks:
                continue
            try:
                parsed = parse_hotkey(spec or "")
            except ValueError as exc:
                errors[action_name] = str(exc)
                log.warning("Invalid hotkey for %s (%r): %s", action_name, spec, exc)
                continue
            if parsed is None:
                continue

            mods, vk = parsed
            hotkey_id = self._next_id
            self._next_id += 1
            ok = _USER32.RegisterHotKey(None, hotkey_id, mods | MOD_NOREPEAT, vk)
            if not ok:
                err_code = ctypes.get_last_error()
                msg = f"Could not register '{spec}' (Win32 error {err_code}; may be in use)"
                errors[action_name] = msg
                log.warning("RegisterHotKey failed for %s: %s", action_name, msg)
                continue
            self._id_to_action[hotkey_id] = action_name
            log.info(
                "Registered global hotkey %s -> %s (id=%d)",
                spec,
                action_name,
                hotkey_id,
            )

        return errors

    def unregister_all(self) -> None:
        if not GLOBAL_HOTKEYS_SUPPORTED or not self._id_to_action:
            self._id_to_action.clear()
            return
        for hotkey_id in list(self._id_to_action):
            _USER32.UnregisterHotKey(None, hotkey_id)
        self._id_to_action.clear()

    def shutdown(self) -> None:
        self.unregister_all()
        if self._installed:
            app = QCoreApplication.instance()
            if app is not None:
                app.removeNativeEventFilter(self)
            self._installed = False

    def nativeEventFilter(self, eventType, message):  # noqa: N802
        if not GLOBAL_HOTKEYS_SUPPORTED:
            return False, 0
        if eventType not in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            return False, 0

        try:
            msg = ctypes.cast(int(message), _MSG_PTR).contents
        except Exception:
            return False, 0

        if msg.message == WM_HOTKEY:
            action_name = self._id_to_action.get(int(msg.wParam))
            cb = self._callbacks.get(action_name) if action_name else None
            if cb is not None:
                QTimer.singleShot(0, cb)
                return True, 0
        return False, 0
