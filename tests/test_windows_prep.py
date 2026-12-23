"""Tests for Windows packaging prep: PCM conversion, hotkeys, OCR, and guards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from assistant.services.audio_format import PcmConverter
from assistant.services.global_hotkeys import (
    DEFAULT_HOTKEYS,
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    MOD_WIN,
    parse_hotkey,
)
from assistant.services.ocr import TESSERACT_MISSING_MESSAGE, ocr_sync
from assistant.utils import capture_utils
from assistant.utils.notifications import notify_user


class TestPcmConverter:
    def test_passthrough_16k_mono_int16(self):
        conv = PcmConverter(
            source_rate=16000, channels=1, sample_format="int16", target_rate=16000
        )
        assert conv.is_passthrough
        src = np.array([0, 1000, -1000, 32767, -32768], dtype="<i2").tobytes()
        # Split across an odd byte boundary to verify partial frame buffering
        out1 = conv.convert(src[:5])
        out2 = conv.convert(src[5:])
        assert out1 + out2 == src

    def test_48k_stereo_float32_to_16k_mono_int16(self):
        conv = PcmConverter(
            source_rate=48000, channels=2, sample_format="float32", target_rate=16000
        )
        assert not conv.is_passthrough
        # 0.5 seconds of 440 Hz sine wave on left + right channels
        n_frames = 24000
        t = np.arange(n_frames, dtype=np.float32) / 48000.0
        tone = 0.5 * np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)
        stereo = np.stack([tone, tone], axis=1).astype("<f4").tobytes()

        # Feed in small chunks to test streaming continuity
        chunks = [stereo[i : i + 1000] for i in range(0, len(stereo), 1000)]
        out = b"".join(conv.convert(c) for c in chunks)
        samples = np.frombuffer(out, dtype="<i2")
        # Expect ~8000 samples for 0.5s at 16 kHz
        assert abs(len(samples) - 8000) <= 5
        # Peak amplitude should remain near 0.5 * 32767 (~16383)
        assert 12000 < int(np.max(np.abs(samples))) < 18000

    def test_44100_mono_int32_to_16k_mono_int16(self):
        conv = PcmConverter(
            source_rate=44100, channels=1, sample_format="int32", target_rate=16000
        )
        # 0.25s of constant DC signal at ~0.25 full scale
        n_frames = 11025
        dc = np.full(n_frames, int(0.25 * 2147483648), dtype="<i4").tobytes()
        out = conv.convert(dc)
        samples = np.frombuffer(out, dtype="<i2")
        assert abs(len(samples) - 4000) <= 5
        assert abs(int(np.median(samples)) - 8192) < 50


class TestParseHotkey:
    def test_valid_hotkeys(self):
        assert parse_hotkey("Ctrl+Space") == (MOD_CONTROL, 0x20)
        assert parse_hotkey("Alt+`") == (MOD_ALT, 0xC0)
        assert parse_hotkey("Ctrl+Q") == (MOD_CONTROL, ord("Q"))
        assert parse_hotkey("alt+shift+space") == (MOD_ALT | MOD_SHIFT, 0x20)
        assert parse_hotkey("Win+Shift+1") == (MOD_WIN | MOD_SHIFT, ord("1"))
        assert parse_hotkey("F9") == (0, 0x78)
        assert parse_hotkey("   ") is None
        for spec in DEFAULT_HOTKEYS.values():
            assert parse_hotkey(spec) is not None

    @pytest.mark.parametrize(
        "spec",
        [
            "R",  # missing modifier for non-function key
            "Ctrl+",  # missing key
            "Ctrl+Alt+A+B",  # multiple keys
            "Ctrl+NotAKey",  # unsupported key
        ],
    )
    def test_invalid_hotkeys_raise(self, spec: str):
        with pytest.raises(ValueError):
            parse_hotkey(spec)


def test_use_portal_screenshots_disabled_on_windows(monkeypatch):
    monkeypatch.setattr(capture_utils.sys, "platform", "win32")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("VII_SCREENSHOT_BACKEND", "portal")
    assert capture_utils.use_portal_screenshots() is False


def test_ocr_sync_raises_clear_message_when_tesseract_missing(monkeypatch):
    monkeypatch.setattr("assistant.services.ocr.is_tesseract_available", lambda: False)
    with pytest.raises(RuntimeError, match=TESSERACT_MISSING_MESSAGE):
        ocr_sync(None)  # type: ignore[arg-type]


def test_notify_user_headless_returns_false():
    assert notify_user("Test Title", "Test message", level="info") is False


def test_configure_logging_writes_file_when_stderr_is_none(tmp_path, monkeypatch):
    import logging
    import sys

    from assistant.logging_config import configure_logging

    log_path = tmp_path / "logs" / "vii-assistant.log"
    monkeypatch.setattr(sys, "stderr", None)
    configured = configure_logging(
        level=logging.INFO, log_file=log_path, capture_qt=False
    )
    assert configured == log_path
    logging.getLogger("test.win").warning("mic failed cleanly")
    for h in logging.getLogger().handlers:
        h.flush()
    content = log_path.read_text(encoding="utf-8")
    assert "mic failed cleanly" in content


def test_port_is_taken_free_and_bound():
    import socket

    from assistant.server.command_client import port_is_taken

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        assert port_is_taken(port) is True
    assert port_is_taken(port) is False


def test_recording_overlay_arming_to_recording_transition_has_no_idle_glitch():
    from assistant.actions.recording import set_recording_active, set_recording_arming
    from assistant.app.view_state import AppViewState
    from assistant.components.recording_overlay.view_model import (
        RecordingOverlayViewModel,
    )
    from assistant.facade import vii

    app_state = AppViewState()

    class _FakeApp:
        view_state = app_state

    prev_app = vii._app
    vii._app = _FakeApp()
    try:
        vm = RecordingOverlayViewModel(app_state)
        modes: list[str] = []
        vm.ui_mode_changed.connect(lambda: modes.append(vm.ui_mode))

        set_recording_arming(True)
        assert vm.ui_mode == "arming"
        assert vm.has_view_state is True

        set_recording_active(True)
        assert vm.ui_mode == "recording"

        set_recording_arming(False)
        set_recording_active(False)
        assert vm.ui_mode == "idle"
        assert vm.has_view_state is False
        assert modes == ["arming", "recording", "idle"]
    finally:
        vii._app = prev_app


def test_configure_logging_excepthooks_installed_once(tmp_path):
    import logging
    import sys

    from assistant.logging_config import configure_logging

    configure_logging(level=logging.INFO, log_file=tmp_path / "a.log")
    hook_after_first = sys.excepthook
    configure_logging(level=logging.INFO, log_file=tmp_path / "b.log")
    assert sys.excepthook is hook_after_first


def test_app_data_dir_scoped_to_vii():
    from assistant import constants

    assert constants.APP_DATA_DIR.name == "vii"
    assert constants.LOGS_DIR == constants.APP_DATA_DIR / "logs"


def test_constants_imports_without_pyside6(monkeypatch):
    """Headless vii-inference must be able to import assistant.constants without PySide6."""
    import builtins
    import importlib
    import sys

    real_import = builtins.__import__

    def _block_pyside6(name, *args, **kwargs):
        if name == "PySide6" or name.startswith("PySide6."):
            raise ImportError("PySide6 intentionally unavailable")
        return real_import(name, *args, **kwargs)

    saved_mod = sys.modules.pop("assistant.constants", None)
    monkeypatch.setattr(builtins, "__import__", _block_pyside6)
    try:
        mod = importlib.import_module("assistant.constants")
        assert mod.QStandardPaths is None
        assert mod.APP_DATA_DIR.name == "vii"
        assert mod.AGENTS_DIR.name == "agents"
    finally:
        sys.modules.pop("assistant.constants", None)
        if saved_mod is not None:
            sys.modules["assistant.constants"] = saved_mod


def test_transcription_detect_device_preloads_onnx_dlls(monkeypatch):
    """_detect_device calls ort.preload_dlls() before checking CUDAExecutionProvider."""
    import sys
    import types

    from assistant.inference import transcription_service

    events: list[str] = []
    fake_ort = types.SimpleNamespace(
        preload_dlls=lambda: events.append("preload"),
        get_available_providers=lambda: (
            events.append("providers")
            or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    assert transcription_service._detect_device() == "cuda"
    assert events == ["preload", "providers"]
