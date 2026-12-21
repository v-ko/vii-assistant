from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from assistant.app.inference_status_view_state import InferenceStatusViewState
from assistant.app.phone_view_state import PhoneViewState
from assistant.app.screen_info import ScreenInfoVS
from assistant.app.settings_view_state import AssistantSettingsViewState
from assistant.app.update_status_view_state import UpdateStatusViewState
from assistant.components.context_viewer.view_state import ContextViewerState
from assistant.components.recording_overlay.view_state import RecordingOverlayViewState
from assistant.components.settings_modal.view_state import SettingsModalViewState
from assistant.components.snippet_overlay.view_state import SnippetOverlayViewState
from assistant.components.vision_overlay.view_state import OverlayViewState


class AppViewState(QObject):
    """Container for top-level UI/application view states."""

    recording_overlay_VS_changed = Signal()
    snippet_overlays_changed = Signal()
    screen_debug_visible_changed = Signal(bool)
    screens_changed = Signal()

    settings_VS: AssistantSettingsViewState
    context_VS: ContextViewerState
    overlay_VS: OverlayViewState
    settings_modal_VS: SettingsModalViewState
    inference_status_VS: InferenceStatusViewState
    update_status_VS: UpdateStatusViewState
    phone_VS: PhoneViewState
    snippet_overlays: list[SnippetOverlayViewState]

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings_VS = AssistantSettingsViewState(parent=self)
        self.context_VS = ContextViewerState(parent=self)
        self.overlay_VS = OverlayViewState(parent=self)
        self.inference_status_VS = InferenceStatusViewState(parent=self)
        self.update_status_VS = UpdateStatusViewState(parent=self)
        self.phone_VS = PhoneViewState(parent=self)
        self._recording_overlay_VS: RecordingOverlayViewState | None = None
        self.settings_modal_VS = SettingsModalViewState(parent=self)
        self.snippet_overlays = []
        self._screens: list[ScreenInfoVS] = []
        self._screen_debug_visible: bool = False
        self.settings_VS.context_updates_allowed_changed.connect(
            self._apply_context_controls
        )
        self._apply_context_controls(self.settings_VS.context_updates_allowed)

    # --- Screens ---

    @property
    def screens(self) -> list[ScreenInfoVS]:
        return self._screens

    @screens.setter
    def screens(self, value: list[ScreenInfoVS]) -> None:
        self._screens = value
        self.screens_changed.emit()

    @property
    def primary_screen_info(self) -> ScreenInfoVS | None:
        for s in self._screens:
            if s.is_primary:
                return s
        return None

    @property
    def capture_screen_info(self) -> ScreenInfoVS | None:
        for s in self._screens:
            if s.is_capture:
                return s
        return None

    @property
    def screen_debug_visible(self) -> bool:
        return self._screen_debug_visible

    @screen_debug_visible.setter
    def screen_debug_visible(self, value: bool) -> None:
        if self._screen_debug_visible == value:
            return
        self._screen_debug_visible = value
        self.screen_debug_visible_changed.emit(value)

    @property
    def recording_overlay_VS(self) -> RecordingOverlayViewState | None:
        return self._recording_overlay_VS

    @recording_overlay_VS.setter
    def recording_overlay_VS(self, value: RecordingOverlayViewState | None) -> None:
        if self._recording_overlay_VS is value:
            return
        self._recording_overlay_VS = value
        self.recording_overlay_VS_changed.emit()

    def _apply_context_controls(self, allowed: bool) -> None:
        self.context_VS.interactions_enabled = allowed
