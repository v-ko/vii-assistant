"""Actions for recording overlay state management.

All recording overlay state mutations go through @action-decorated functions.
The view model reacts to view state signals automatically.
"""

from __future__ import annotations

from sivkit.libs.action import action

from assistant.components.recording_overlay.view_state import RecordingOverlayViewState
from assistant.facade import vii


@action("recording.set_overlay_visible")
def set_overlay_visible(visible: bool) -> None:
    """Show or hide the recording overlay view state."""
    if visible:
        if vii.app.view_state.recording_overlay_VS is None:
            vii.app.view_state.recording_overlay_VS = RecordingOverlayViewState(
                parent=vii.app.view_state
            )
    else:
        if vii.app.view_state.recording_overlay_VS is not None:
            vii.app.view_state.recording_overlay_VS = None


def _maybe_hide(vs: RecordingOverlayViewState) -> None:
    """Hide overlay when all modes are inactive."""
    if (
        not vs.recording_arming
        and not vs.recording_active
        and not vs.transcribing_active
        and not vs.call_active
    ):
        set_overlay_visible(False)


@action("recording.set_recording_arming")
def set_recording_arming(active: bool) -> None:
    """Update recording_arming flag on the overlay view state."""
    vs = vii.app.view_state.recording_overlay_VS
    if vs is None:
        if active:
            set_overlay_visible(True)
            vs = vii.app.view_state.recording_overlay_VS
            assert vs is not None
        else:
            return
    vs.recording_arming = active
    _maybe_hide(vs)


@action("recording.set_recording_active")
def set_recording_active(active: bool) -> None:
    """Update recording_active flag on the overlay view state."""
    vs = vii.app.view_state.recording_overlay_VS
    if vs is None:
        if active:
            set_overlay_visible(True)
            vs = vii.app.view_state.recording_overlay_VS
            assert vs is not None
        else:
            return
    vs.recording_active = active
    if active:
        vs.recording_arming = False
    _maybe_hide(vs)


@action("recording.set_transcribing_active")
def set_transcribing_active(active: bool) -> None:
    """Update transcribing_active flag on the overlay view state."""
    vs = vii.app.view_state.recording_overlay_VS
    if vs is None:
        if active:
            set_overlay_visible(True)
            vs = vii.app.view_state.recording_overlay_VS
            assert vs is not None
        else:
            return
    vs.transcribing_active = active
    _maybe_hide(vs)


@action("recording.set_call_active")
def set_call_active(active: bool) -> None:
    """Update call_active flag on the overlay view state (phone audio dictation)."""
    vs = vii.app.view_state.recording_overlay_VS
    if vs is None:
        if active:
            set_overlay_visible(True)
            vs = vii.app.view_state.recording_overlay_VS
            assert vs is not None
        else:
            return
    vs.call_active = active
    _maybe_hide(vs)
