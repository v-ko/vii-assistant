"""QML ViewModel for the settings modal.

Exposes SettingsModalViewState properties and actions to QML.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

import segno
from PySide6.QtCore import Property, QObject, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices

from assistant.actions.phone import (
    remove_phone,
    set_fcm_service_account,
    set_phone_account,
    set_phone_auto_listen,
    set_phone_listening,
    start_pairing,
)
from assistant.actions.terminal import (
    set_hotkey,
    set_inference_server_mode,
    set_inference_server_url,
    set_input_device,
    set_max_saved_recordings,
    set_settings_modal_visible,
)
from assistant.constants import RECORDINGS_DIR
from assistant.facade import vii
from assistant.procedures.models import (
    activate_asr_model,
    cancel_asr_model_download,
    cancel_llama_runtime_download,
    delete_asr_model,
    delete_llama_runtime,
    download_asr_model,
    download_llama_runtime,
    ensure_asr_models_polling,
    refresh_asr_models,
    refresh_llama_runtime,
)
from assistant.procedures.transcription import transcribe_file
from assistant.services.audio_recording import AudioRecordingService
from assistant.services.global_hotkeys import GLOBAL_HOTKEYS_SUPPORTED

if TYPE_CHECKING:
    from assistant.app.view_state import AppViewState

log = logging.getLogger(__name__)


class SettingsModalViewModel(QObject):
    """ViewModel exposed to QML as 'settingsModalVM'."""

    visible_changed = Signal()
    sample_file_progress_changed = Signal()
    available_input_devices_changed = Signal()
    selected_input_device_index_changed = Signal()
    max_saved_recordings_changed = Signal()
    phone_account_changed = Signal()
    pairing_qr_changed = Signal()
    inference_server_mode_changed = Signal()
    inference_server_url_changed = Signal()
    active_server_url_changed = Signal()
    using_local_server_changed = Signal()
    push_test_status_changed = Signal()
    asr_models_changed = Signal()
    asr_active_model_changed = Signal()
    asr_activating_model_changed = Signal()
    asr_error_changed = Signal()
    llama_runtime_changed = Signal()
    llama_runtime_error_changed = Signal()
    hotkeys_changed = Signal()
    hotkey_errors_changed = Signal()

    def __init__(self, app_state: AppViewState, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._push_test_status = ""
        vs = app_state.settings_modal_VS
        vs.visible_changed.connect(self.visible_changed)
        vs.phone_section_vs.account_changed.connect(self.phone_account_changed)
        vs.server_section_vs.inference_server_mode_changed.connect(
            self.inference_server_mode_changed
        )
        vs.server_section_vs.inference_server_url_changed.connect(
            self.inference_server_url_changed
        )
        vs.server_section_vs.active_server_url_changed.connect(
            self.active_server_url_changed
        )
        vs.server_section_vs.using_local_server_changed.connect(
            self.using_local_server_changed
        )
        vs.hotkeys_section_vs.bindings_changed.connect(self.hotkeys_changed)
        vs.hotkeys_section_vs.errors_changed.connect(self.hotkey_errors_changed)
        vs.asr_models_section_vs.models_changed.connect(self.asr_models_changed)
        vs.asr_models_section_vs.active_model_changed.connect(
            self.asr_active_model_changed
        )
        vs.asr_models_section_vs.activating_model_changed.connect(
            self.asr_activating_model_changed
        )
        vs.asr_models_section_vs.error_message_changed.connect(self.asr_error_changed)
        vs.llama_runtime_section_vs.runtime_changed.connect(self.llama_runtime_changed)
        vs.llama_runtime_section_vs.error_message_changed.connect(
            self.llama_runtime_error_changed
        )
        app_state.phone_VS.pairing_text_changed.connect(self.pairing_qr_changed)
        vs.transcription_section_vs.sample_file_progress_changed.connect(
            self.sample_file_progress_changed
        )
        vs.transcription_section_vs.available_input_devices_changed.connect(
            self.available_input_devices_changed
        )
        vs.transcription_section_vs.selected_input_device_changed.connect(
            self._on_selected_device_changed
        )
        vs.transcription_section_vs.max_saved_recordings_changed.connect(
            self.max_saved_recordings_changed
        )
        vs.visible_changed.connect(self._on_visible_changed)

    def _on_visible_changed(self, visible: bool) -> None:
        if visible:
            self._refresh_input_devices()
            refresh_asr_models(check_server_status=True).catch(
                lambda exc: log.warning("refresh_asr_models failed: %s", exc)
            )
            refresh_llama_runtime().catch(
                lambda exc: log.warning("refresh_llama_runtime failed: %s", exc)
            )
            ensure_asr_models_polling()

    def _on_selected_device_changed(self) -> None:
        self.selected_input_device_index_changed.emit()

    def _refresh_input_devices(self) -> None:
        """Refresh the list of available input devices."""
        devices = AudioRecordingService.available_input_devices()
        ts_vs = vii.app.view_state.settings_modal_VS.transcription_section_vs
        ts_vs.available_input_devices = devices
        self.available_input_devices_changed.emit()
        self.selected_input_device_index_changed.emit()

    # ── Properties ──

    @Property(bool, notify=visible_changed)
    def visible(self) -> bool:
        return vii.app.view_state.settings_modal_VS.visible

    @Property(float, notify=sample_file_progress_changed)
    def sampleFileProgress(self) -> float:
        p = (
            vii.app.view_state.settings_modal_VS.transcription_section_vs.sample_file_progress
        )
        return p if p is not None else -1.0

    @Property(bool, notify=sample_file_progress_changed)
    def sampleFileInProgress(self) -> bool:
        return (
            vii.app.view_state.settings_modal_VS.transcription_section_vs.sample_file_progress
            is not None
        )

    @Property(list, notify=available_input_devices_changed)
    def inputDeviceNames(self) -> list[str]:
        """Return device descriptions for the ComboBox model (with 'System Default' first)."""
        devices = (
            vii.app.view_state.settings_modal_VS.transcription_section_vs.available_input_devices
        )
        return ["System Default"] + [d["description"] for d in devices]

    @Property(int, notify=selected_input_device_index_changed)
    def selectedInputDeviceIndex(self) -> int:
        """Index into inputDeviceNames (0 = System Default)."""
        ts_vs = vii.app.view_state.settings_modal_VS.transcription_section_vs
        selected_id = ts_vs.selected_input_device
        if not selected_id:
            return 0
        for i, dev in enumerate(ts_vs.available_input_devices):
            if dev["id"] == selected_id:
                return i + 1  # +1 because index 0 is "System Default"
        return 0

    @Property(int, notify=max_saved_recordings_changed)
    def maxSavedRecordings(self) -> int:
        return (
            vii.app.view_state.settings_modal_VS.transcription_section_vs.max_saved_recordings
        )

    @Property("QVariantMap", notify=phone_account_changed)
    def phoneAccount(self) -> dict:
        return vii.app.view_state.settings_modal_VS.phone_section_vs.account

    # The pairing text as a PNG data URI, empty while there is no text.
    @Property(str, notify=pairing_qr_changed)
    def pairingQr(self) -> str:
        text = vii.app.view_state.phone_VS.pairing_text
        return segno.make_qr(text).png_data_uri(scale=4) if text else ""

    @Property(str, notify=inference_server_mode_changed)
    def inferenceServerMode(self) -> str:
        return (
            vii.app.view_state.settings_modal_VS.server_section_vs.inference_server_mode
        )

    @Property(str, notify=inference_server_url_changed)
    def inferenceServerUrl(self) -> str:
        return (
            vii.app.view_state.settings_modal_VS.server_section_vs.inference_server_url
        )

    @Property(str, notify=active_server_url_changed)
    def activeServerUrl(self) -> str:
        return vii.app.view_state.settings_modal_VS.server_section_vs.active_server_url

    @Property(bool, notify=using_local_server_changed)
    def usingLocalServer(self) -> bool:
        return vii.app.view_state.settings_modal_VS.server_section_vs.using_local_server

    @Property(str, notify=push_test_status_changed)
    def pushTestStatus(self) -> str:
        return self._push_test_status

    @Property("QVariantList", notify=asr_models_changed)
    def asrModels(self) -> list[dict]:
        return vii.app.view_state.settings_modal_VS.asr_models_section_vs.models

    @Property(str, notify=asr_active_model_changed)
    def asrActiveModel(self) -> str:
        return vii.app.view_state.settings_modal_VS.asr_models_section_vs.active_model

    @Property(str, notify=asr_activating_model_changed)
    def asrActivatingModel(self) -> str:
        return (
            vii.app.view_state.settings_modal_VS.asr_models_section_vs.activating_model
        )

    @Property(str, notify=asr_error_changed)
    def asrErrorMessage(self) -> str:
        return vii.app.view_state.settings_modal_VS.asr_models_section_vs.error_message

    @Property("QVariantMap", notify=llama_runtime_changed)
    def llamaRuntime(self) -> dict:
        return vii.app.view_state.settings_modal_VS.llama_runtime_section_vs.runtime

    @Property(str, notify=llama_runtime_error_changed)
    def llamaRuntimeErrorMessage(self) -> str:
        return (
            vii.app.view_state.settings_modal_VS.llama_runtime_section_vs.error_message
        )

    @Property(bool, constant=True)
    def globalHotkeysSupported(self) -> bool:
        return GLOBAL_HOTKEYS_SUPPORTED

    @Property("QVariantMap", notify=hotkeys_changed)
    def hotkeyBindings(self) -> dict:
        return vii.app.view_state.settings_modal_VS.hotkeys_section_vs.bindings

    @Property("QVariantMap", notify=hotkey_errors_changed)
    def hotkeyErrors(self) -> dict:
        return vii.app.view_state.settings_modal_VS.hotkeys_section_vs.errors

    def _set_push_test_status(self, message: str) -> None:
        if self._push_test_status != message:
            self._push_test_status = message
            self.push_test_status_changed.emit()

    # ── Slots ──

    @Slot()
    def show(self) -> None:
        set_settings_modal_visible(True)

    @Slot()
    def hide(self) -> None:
        set_settings_modal_visible(False)

    @Slot(int)
    def setInputDevice(self, index: int) -> None:
        """Set the input device by ComboBox index (0 = System Default)."""

        ts_vs = vii.app.view_state.settings_modal_VS.transcription_section_vs
        if index <= 0:
            device_id = ""
        else:
            devices = ts_vs.available_input_devices
            if index - 1 < len(devices):
                device_id = devices[index - 1]["id"]
            else:
                device_id = ""

        set_input_device(device_id)

    @Slot(str)
    def setInferenceServerMode(self, mode: str) -> None:
        set_inference_server_mode(mode)
        refresh_asr_models(check_server_status=True).catch(
            lambda exc: log.warning("refresh_asr_models failed: %s", exc)
        )
        refresh_llama_runtime().catch(
            lambda exc: log.warning("refresh_llama_runtime failed: %s", exc)
        )
        ensure_asr_models_polling()

    @Slot(str)
    def setInferenceServerUrl(self, url: str) -> None:
        set_inference_server_url(url)
        refresh_asr_models(check_server_status=True).catch(
            lambda exc: log.warning("refresh_asr_models failed: %s", exc)
        )
        refresh_llama_runtime().catch(
            lambda exc: log.warning("refresh_llama_runtime failed: %s", exc)
        )
        ensure_asr_models_polling()

    @Slot(str, str)
    def setHotkey(self, action_name: str, shortcut: str) -> None:
        set_hotkey(action_name, shortcut)

    @Slot(str, str, str)
    def setPhoneAccount(self, service: str, account: str, password: str) -> None:
        set_phone_account(service, account, password)

    @Slot(bool)
    def setPhoneAutoListen(self, enabled: bool) -> None:
        set_phone_auto_listen(enabled)

    @Slot()
    def startPhonePairing(self) -> None:
        start_pairing()

    @Slot()
    def cancelPhonePairing(self) -> None:
        set_phone_listening(False)

    @Slot()
    def removePhone(self) -> None:
        remove_phone()

    @Slot(str)
    def setFcmServiceAccount(self, path: str) -> None:
        set_fcm_service_account(path)

    @Slot(str)
    def sendTestPush(self, push_type: str) -> None:
        kind = "call" if push_type == "call" else "alert"
        self._set_push_test_status(f"Sending test {kind}…")

        async def _send() -> None:
            try:
                await vii.fcm_push.send_push(
                    push_type=kind,
                    title="Vii",
                    body=(
                        "Test call from desktop"
                        if kind == "call"
                        else "Test alert from desktop"
                    ),
                )
                self._set_push_test_status(f"Sent test {kind}.")
            except Exception as exc:  # noqa: BLE001
                log.warning("Test push failed: %s", exc)
                self._set_push_test_status(f"Push failed: {exc}")

        try:
            asyncio.get_running_loop().create_task(_send())
        except RuntimeError:
            self._set_push_test_status("Push failed: event loop is not running")

    @Slot(str)
    def transcribeFile(self, file_path: str) -> None:
        """Start transcription of the given audio file."""
        if file_path.startswith("file://"):
            local = QUrl(file_path).toLocalFile()
            if local:
                file_path = local
        transcribe_file(file_path)

    @Slot()
    def openRecordingsFolder(self) -> None:
        """Open the recordings folder in the system file manager."""
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(RECORDINGS_DIR)))

    @Slot(int)
    def setMaxSavedRecordings(self, count: int) -> None:
        set_max_saved_recordings(count)

    @Slot()
    def refreshAsrModels(self) -> None:
        refresh_asr_models(check_server_status=True).catch(
            lambda exc: log.warning("refreshAsrModels failed: %s", exc)
        )
        refresh_llama_runtime().catch(
            lambda exc: log.warning("refresh_llama_runtime failed: %s", exc)
        )

    @Slot()
    def downloadLlamaRuntime(self) -> None:
        download_llama_runtime().catch(
            lambda exc: log.warning("downloadLlamaRuntime failed: %s", exc)
        )

    @Slot()
    def cancelLlamaRuntimeDownload(self) -> None:
        cancel_llama_runtime_download().catch(
            lambda exc: log.warning("cancelLlamaRuntimeDownload failed: %s", exc)
        )

    @Slot()
    def deleteLlamaRuntime(self) -> None:
        delete_llama_runtime().catch(
            lambda exc: log.warning("deleteLlamaRuntime failed: %s", exc)
        )

    @Slot(str)
    def downloadAsrModel(self, model_key: str) -> None:
        download_asr_model(model_key).catch(
            lambda exc: log.warning("downloadAsrModel failed: %s", exc)
        )

    @Slot(str)
    def cancelAsrDownload(self, model_key: str) -> None:
        cancel_asr_model_download(model_key).catch(
            lambda exc: log.warning("cancelAsrDownload failed: %s", exc)
        )

    @Slot(str)
    def deleteAsrModel(self, model_key: str) -> None:
        delete_asr_model(model_key).catch(
            lambda exc: log.warning("deleteAsrModel failed: %s", exc)
        )

    @Slot(str)
    def activateAsrModel(self, model_key: str) -> None:
        activate_asr_model(model_key).catch(
            lambda exc: log.warning("activateAsrModel failed: %s", exc)
        )

    @Slot()
    def unloadAsrModel(self) -> None:
        activate_asr_model(None).catch(
            lambda exc: log.warning("unloadAsrModel failed: %s", exc)
        )
