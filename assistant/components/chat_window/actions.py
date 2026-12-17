"""Synchronous SivKit @action functions for Vii's desktop Chat window."""

from __future__ import annotations

from sivkit.libs.action import action

from assistant.components.chat_window.view_state import (
    DEFAULT_WINDOW_TITLE,
    DEFAULT_ZOOM_FACTOR,
    MAX_ZOOM_FACTOR,
    MIN_ZOOM_FACTOR,
    ZOOM_LEVELS,
    ChatWindowViewState,
    clamp_zoom_factor,
)

_ZOOM_EPS = 1e-6


def next_zoom_in(current: float) -> float:
    """Return the next higher standard zoom step, clamped at MAX_ZOOM_FACTOR."""
    base = clamp_zoom_factor(current)
    for level in ZOOM_LEVELS:
        if level > base + _ZOOM_EPS:
            return level
    return MAX_ZOOM_FACTOR


def next_zoom_out(current: float) -> float:
    """Return the next lower standard zoom step, clamped at MIN_ZOOM_FACTOR."""
    base = clamp_zoom_factor(current)
    for level in reversed(ZOOM_LEVELS):
        if level < base - _ZOOM_EPS:
            return level
    return MIN_ZOOM_FACTOR


@action("chat_window.set_selected_session")
def set_selected_session(state: ChatWindowViewState, session_id: str | None) -> None:
    state.selectedSessionId = (session_id or "").strip()


@action("chat_window.set_popped_out")
def set_chat_popped_out(
    state: ChatWindowViewState,
    popped_out: bool,
    *,
    raise_window: bool = True,
) -> None:
    flag = bool(popped_out)
    state.poppedOut = flag
    if flag and raise_window:
        state.raiseRequested.emit()


@action("chat_window.open_session")
def open_chat_session(
    terminal_state,
    chat_state: ChatWindowViewState,
    session_id: str,
) -> None:
    """Select a session and surface whichever host currently displays the chat."""
    normalized = (session_id or "").strip()
    if normalized:
        chat_state.selectedSessionId = normalized
    if chat_state.poppedOut:
        chat_state.raiseRequested.emit()
    elif terminal_state is not None:
        terminal_state.visible = True


@action("chat_window.update_window_title")
def update_window_title(state: ChatWindowViewState, title: str) -> None:
    cleaned = title.strip() if title else ""
    state.windowTitle = cleaned or DEFAULT_WINDOW_TITLE


@action("chat_window.toggle_dev_tools")
def toggle_dev_tools(state: ChatWindowViewState) -> None:
    state.devToolsVisible = not state.devToolsVisible


@action("chat_window.set_zoom_factor")
def set_zoom_factor(
    state: ChatWindowViewState,
    zoom_factor: float,
    *,
    show_feedback: bool = True,
) -> None:
    state.zoomFactor = clamp_zoom_factor(zoom_factor)
    if show_feedback:
        state.zoomFeedbackRequested.emit(state.zoomFactor)


@action("chat_window.zoom_in")
def zoom_in(state: ChatWindowViewState) -> None:
    state.zoomFactor = next_zoom_in(state.zoomFactor)
    state.zoomFeedbackRequested.emit(state.zoomFactor)


@action("chat_window.zoom_out")
def zoom_out(state: ChatWindowViewState) -> None:
    state.zoomFactor = next_zoom_out(state.zoomFactor)
    state.zoomFeedbackRequested.emit(state.zoomFactor)


@action("chat_window.reset_zoom")
def reset_zoom(state: ChatWindowViewState) -> None:
    state.zoomFactor = DEFAULT_ZOOM_FACTOR
    state.zoomFeedbackRequested.emit(state.zoomFactor)
