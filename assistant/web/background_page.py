"""Desktop side of phone calls: the phone link page, loaded without a window."""

from __future__ import annotations

import json
import logging
import socket

from PySide6.QtCore import QObject, QUrl
from PySide6.QtWebEngineCore import (
    QWebEnginePage,
    QWebEngineProfile,
    QWebEngineScript,
    QWebEngineSettings,
)

from assistant.actions.phone import set_phone_status
from assistant.app.phone_view_state import PhoneViewState
from assistant.constants import APP_DATA_DIR, CACHE_DIR
from assistant.facade import vii
from assistant.web.page_token import PAGE_TOKEN

log = logging.getLogger(__name__)


class _Page(QWebEnginePage):
    def __init__(
        self,
        profile: QWebEngineProfile,
        allowed_url: QUrl,
        parent: QObject | None = None,
    ):
        super().__init__(profile, parent)
        self._allowed_url = allowed_url

    # Prevent window.VII_PHONE_CONFIG (XMPP password + PAGE_TOKEN) from leaking off-origin.
    def acceptNavigationRequest(self, url, nav_type, is_main_frame):
        if (
            url.scheme() != self._allowed_url.scheme()
            or url.authority() != self._allowed_url.authority()
        ):
            log.warning("phone page blocked navigation to %s", url.toString())
            return False
        return super().acceptNavigationRequest(url, nav_type, is_main_frame)

    # The page logs its call progress to the console.
    def javaScriptConsoleMessage(self, level, message, line_number, source_id):
        log.info("phone page: %s", message)
        set_phone_status(message)


class PhoneBackgroundPage(QObject):
    """Keeps the page loaded while listening is on."""

    def __init__(
        self, phone_vs: PhoneViewState, url: str, parent: QObject | None = None
    ):
        super().__init__(parent)
        self._vs = phone_vs
        self._url = QUrl(url)
        # Persistent, so the page keeps its key pair in IndexedDB. Pin storage and cache paths
        # explicitly under APP_DATA_DIR / CACHE_DIR so Qt metadata changes can never orphan
        # the paired device identity. A later sibling of this object, so Qt deletes it after
        # the pages, as Qt requires.
        self._profile = QWebEngineProfile("vii-phone", parent)
        self._profile.setPersistentStoragePath(
            str(APP_DATA_DIR / "QtWebEngine" / "vii-phone")
        )
        self._profile.setCachePath(str(CACHE_DIR / "QtWebEngine" / "vii-phone"))
        self._page: _Page | None = None
        phone_vs.listening_changed.connect(self._on_listening_changed)

    def _on_listening_changed(self, listening: bool) -> None:
        if listening:
            self._start()
        elif self._page is not None:
            self._page.deleteLater()
            self._page = None
            set_phone_status("off")

    def _start(self) -> None:
        page = _Page(self._profile, self._url, self)
        # Nobody clicks the hidden page, so allow sound without a click.
        page.settings().setAttribute(
            QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture, False
        )
        # The page reads the account, the paired phone and the modes at startup.
        phone = vii.get_config().phone
        config = {
            "service": phone["service"],
            "account": phone["account"],
            "password": phone["password"],
            "name": f"vii on {socket.gethostname()}",
            # In pairing mode the page accepts only a new pairing, which can be the same phone again.
            "phone": None if self._vs.pairing else phone.get("device"),
            "pairing": self._vs.pairing,
            "newPassword": phone.get("new_password"),
            "apiToken": PAGE_TOKEN,
        }
        script = QWebEngineScript()
        script.setName("viiPhoneConfig")
        script.setSourceCode(f"window.VII_PHONE_CONFIG = {json.dumps(config)};")
        script.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation)
        script.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)
        page.scripts().insert(script)
        page.loadFinished.connect(self._on_load_finished)
        page.load(self._url)
        self._page = page
        set_phone_status("loading")

    def _on_load_finished(self, ok: bool) -> None:
        if not ok:
            set_phone_status("page failed to load")
