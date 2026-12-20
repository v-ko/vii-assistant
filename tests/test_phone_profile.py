"""Regression tests for Qt app identity, flat QSettings, and PhoneBackgroundPage storage paths."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_qt_app_identity_and_phone_profile_paths(tmp_path: Path) -> None:
    """Verify Vii keeps flat vii paths and pins the phone WebEngine profile."""
    cfg_dir = tmp_path / "cfg"
    data_home = tmp_path / "data"
    cache_home = tmp_path / "cache"
    env = {
        **os.environ,
        "QT_QPA_PLATFORM": "offscreen",
        "VII_CONFIG_DIR": str(cfg_dir),
        "XDG_DATA_HOME": str(data_home),
        "XDG_CACHE_HOME": str(cache_home),
    }
    env.pop("VII_DATA_DIR", None)
    env.pop("VII_CACHE_DIR", None)
    script = """
from pathlib import Path
from PySide6.QtCore import QCoreApplication
from PySide6.QtWebEngineQuick import QtWebEngineQuick

QtWebEngineQuick.initialize()

from assistant.app.view_state import AppViewState
from assistant.app.qml_app import ViiQmlApp
from assistant.constants import APP_DATA_DIR, APP_DISPLAY_NAME, APP_NAME, CACHE_DIR
from assistant.web.background_page import PhoneBackgroundPage

vs = AppViewState()
app = ViiQmlApp(vs)

assert app.organizationName() == "", f"unexpected org: {app.organizationName()!r}"
assert app.applicationName() == APP_NAME == "vii"
assert app.applicationDisplayName() == APP_DISPLAY_NAME == "Vii"
assert Path(app._chat_settings.fileName()) == Path(
    __import__("os").environ["VII_CONFIG_DIR"]
) / "ui-settings.ini", f"unexpected QSettings path: {app._chat_settings.fileName()!r}"

# Even if org/app metadata is mutated later, PhoneBackgroundPage stays pinned to APP_DATA_DIR.
QCoreApplication.setOrganizationName("SomeOtherOrg")
QCoreApplication.setApplicationName("SomeOtherApp")

page = PhoneBackgroundPage(vs.phone_VS, "http://127.0.0.1:51177/phone-link/", parent=app)
assert Path(page._profile.persistentStoragePath()) == APP_DATA_DIR / "QtWebEngine" / "vii-phone", (
    f"unexpected storage path: {page._profile.persistentStoragePath()!r}"
)
assert Path(page._profile.cachePath()) == CACHE_DIR / "QtWebEngine" / "vii-phone", (
    f"unexpected cache path: {page._profile.cachePath()!r}"
)
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "OK" in proc.stdout
