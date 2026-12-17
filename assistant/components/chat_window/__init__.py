"""Detached desktop Chat window, zoom handling, and cross-webview sync for Vii."""

from assistant.components.chat_window.actions import (
    open_chat_session,
    reset_zoom,
    set_chat_popped_out,
    set_selected_session,
    set_zoom_factor,
    toggle_dev_tools,
    update_window_title,
    zoom_in,
    zoom_out,
)
from assistant.components.chat_window.controller import (
    ChatWindowController,
    ChatWindowZoomFilter,
    load_saved_zoom_factor,
    save_zoom_factor,
)
from assistant.components.chat_window.hub import DesktopChatHub
from assistant.components.chat_window.view_state import (
    DEFAULT_WINDOW_TITLE,
    DEFAULT_ZOOM_FACTOR,
    MAX_ZOOM_FACTOR,
    MIN_ZOOM_FACTOR,
    ZOOM_LEVELS,
    ChatWindowViewState,
    clamp_zoom_factor,
)

__all__ = [
    "ChatWindowController",
    "ChatWindowViewState",
    "ChatWindowZoomFilter",
    "DEFAULT_WINDOW_TITLE",
    "DEFAULT_ZOOM_FACTOR",
    "DesktopChatHub",
    "MAX_ZOOM_FACTOR",
    "MIN_ZOOM_FACTOR",
    "ZOOM_LEVELS",
    "clamp_zoom_factor",
    "load_saved_zoom_factor",
    "open_chat_session",
    "reset_zoom",
    "save_zoom_factor",
    "set_chat_popped_out",
    "set_selected_session",
    "set_zoom_factor",
    "toggle_dev_tools",
    "update_window_title",
    "zoom_in",
    "zoom_out",
]
