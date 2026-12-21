import logging
import os
import sys

from PySide6.QtCore import QObject, QSettings, Qt, QUrl
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPixmap,
    QScreen,
    QWindow,
)
from PySide6.QtQml import QQmlApplicationEngine, QQmlComponent
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon
from sivkit.loop import set_main_loop
from sivkit.platform.qt_widgets.qt_main_loop import QtMainLoop

from assistant.actions.terminal import toggle_terminal
from assistant.app.screen_info import ScreenInfoData
from assistant.app.view_model import AppViewModel
from assistant.app.view_state import AppViewState
from assistant.components.chat_window.actions import set_zoom_factor
from assistant.components.chat_window.controller import (
    ChatWindowController,
    load_saved_zoom_factor,
)
from assistant.components.chat_window.view_state import ChatWindowViewState
from assistant.components.context_viewer.list_model import ContextListModel
from assistant.components.recording_overlay.view_model import RecordingOverlayViewModel
from assistant.components.settings_modal.view_model import SettingsModalViewModel
from assistant.components.snippet_overlay.view_model import SnippetViewModel
from assistant.components.terminal_window.view_state import TerminalViewState
from assistant.components.vision_overlay.widget import ModelVisionOverlay
from assistant.constants import APP_DISPLAY_NAME, APP_NAME, PACKAGE_DIR
from assistant.facade import vii
from assistant.projections import project_screen_layout
from assistant.services.config_file_adapter import resolve_config_dir
from assistant.utils.misc import get_screen_by_name

log = logging.getLogger(__name__)

QML_DIR = PACKAGE_DIR / "components"
TRAY_ICON_GLYPH = "\u2164"  # ROMAN NUMERAL FIVE


class ViiQmlApp(QApplication):

    def __init__(self, view_state: AppViewState):
        if not os.environ.get("QT_QUICK_CONTROLS_STYLE"):
            QQuickStyle.setStyle("Fusion")
        super().__init__(sys.argv)
        self.styleHints().colorSchemeChanged.connect(self._on_color_scheme_changed)
        set_main_loop(QtMainLoop(self))
        # Keep organizationName empty and applicationName="vii" (matching assistant.paths /
        # assistant.constants) so QStandardPaths and QtWebEngine profiles stay flat under
        # ~/.local/share/vii and ~/.cache/vii without org folder nesting.
        self.setOrganizationName("")
        self.setApplicationName(APP_NAME)
        self.setApplicationDisplayName(APP_DISPLAY_NAME)
        self.setDesktopFileName("vii-assistant")
        self.setQuitOnLastWindowClosed(False)

        self.view_state = view_state
        self.terminal_state = TerminalViewState(self.view_state)
        self.chat_state = ChatWindowViewState(parent=self)
        self._chat_settings = QSettings(
            str(resolve_config_dir() / "ui-settings.ini"),
            QSettings.Format.IniFormat,
        )
        set_zoom_factor(
            self.chat_state,
            load_saved_zoom_factor(self._chat_settings),
            show_feedback=False,
        )
        self.chat_controller = ChatWindowController(
            self.chat_state,
            settings=self._chat_settings,
            parent=self,
        )

        # View models (only need app_state, no QML engine)
        self.app_view_model = AppViewModel(parent=self)
        self.context_model = ContextListModel(self.view_state.context_VS, parent=self)
        self.recording_overlay_view_model = RecordingOverlayViewModel(view_state)
        self.settings_modal_view_model = SettingsModalViewModel(view_state)
        self.snippet_view_model = SnippetViewModel(view_state)

        # Will be initialized in init_ui()
        self._engine: QQmlApplicationEngine | None = None
        self._root_window = None
        self._chat_window_component = None
        self._chat_window = None
        self._recording_overlay_component = None
        self._recording_overlay_windows: list[QObject] = []
        self.overlay: ModelVisionOverlay | None = None
        self._screen_debug_widget = None

    def init_ui(self) -> None:
        """Create QML engine, load UI, set up tray icon.

        Must be called after all services are registered on the facade.
        """
        # QML engine
        self._engine = QQmlApplicationEngine()
        ctx = self.engine.rootContext()
        ctx.setContextProperty("settingsState", self.view_state.settings_VS)
        ctx.setContextProperty("inferenceStatusVS", self.view_state.inference_status_VS)
        ctx.setContextProperty("updateStatusVS", self.view_state.update_status_VS)
        ctx.setContextProperty("phoneVS", self.view_state.phone_VS)
        ctx.setContextProperty("contextState", self.view_state.context_VS)
        ctx.setContextProperty("contextModel", self.context_model)
        ctx.setContextProperty("terminalState", self.terminal_state)
        ctx.setContextProperty("chatState", self.chat_state)
        ctx.setContextProperty("chatController", self.chat_controller)
        ctx.setContextProperty("appVM", self.app_view_model)
        ctx.setContextProperty("recordingOverlayVM", self.recording_overlay_view_model)
        ctx.setContextProperty("settingsModalVM", self.settings_modal_view_model)
        ctx.setContextProperty("snippetVM", self.snippet_view_model)

        self.app_view_model.bind_screen_share()

        # Add QML import path for local components
        self.engine.addImportPath(str(QML_DIR))

        # Load main QML
        qml_file = QML_DIR / "terminal_window" / "TerminalWindow.qml"
        self.engine.load(QUrl.fromLocalFile(str(qml_file)))
        if not self.engine.rootObjects():
            log.error("Failed to load QML file: %s", qml_file)
            sys.exit(1)

        self._root_window = self.engine.rootObjects()[0]
        if isinstance(self._root_window, QWindow):
            self.chat_controller.install_zoom_filter(
                self._root_window, target_object_name="sessionsViewContainer"
            )

        # Load detached chat window QML
        self._create_chat_window()

        # Load recording overlay QML (one window per screen)
        self._create_recording_overlays()

        # Screen debug widget (lazy, shown via view state signal)
        self.view_state.screen_debug_visible_changed.connect(
            self._on_screen_debug_changed
        )

        self.setup_tray_icon()

    @property
    def engine(self) -> QQmlApplicationEngine:
        if self._engine is None:
            raise RuntimeError("QML engine not initialized yet. Call init_ui() first.")
        return self._engine

    def setup_tray_icon(self):
        self.tray_icon = QSystemTrayIcon()
        self.tray_icon.setToolTip("Desktop Screenshot Assistant")
        self.tray_icon.setIcon(self._glyph_icon(TRAY_ICON_GLYPH))

        tray_menu = QMenu()

        self.terminal_action = QAction("Toggle Terminal", self)
        self.terminal_action.triggered.connect(toggle_terminal)
        tray_menu.addAction(self.terminal_action)

        self.update_action = QAction("Check for Updates", self)
        self.update_action.triggered.connect(self._on_tray_update_triggered)
        tray_menu.addAction(self.update_action)
        self.view_state.update_status_VS.status_changed.connect(
            self._sync_tray_update_action
        )
        self._sync_tray_update_action()

        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self.quit)
        tray_menu.addAction(quit_action)

        self.tray_icon.setContextMenu(tray_menu)
        self.tray_icon.activated.connect(self._on_tray_icon_activated)
        self.tray_icon.show()

    def _sync_tray_update_action(self) -> None:
        action = getattr(self, "update_action", None)
        if action is None:
            return
        vs = self.view_state.update_status_VS
        if vs.updating:
            action.setText("Updating Vii…")
            action.setEnabled(False)
        elif vs.state in ("update_available", "restart_required"):
            suffix = f" ({vs.behind})" if vs.behind > 1 else ""
            action.setText(f"Update & Restart Vii{suffix}")
            action.setEnabled(True)
        elif vs.state == "dirty":
            action.setText("Update Available (dirty tree)")
            action.setEnabled(True)
        else:
            action.setText("Check for Updates")
            action.setEnabled(True)

    def _on_tray_update_triggered(self) -> None:
        vs = self.view_state.update_status_VS
        if vs.can_apply:
            self.app_view_model.applyUpdate()
        else:
            self.app_view_model.checkForUpdates()

    def _glyph_icon(self, glyph: str, size: int = 64) -> QIcon:
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        font = QFont()
        font.setBold(True)
        font.setPixelSize(int(size * 0.9))
        painter.setFont(font)
        painter.setPen(QColor(self.palette().windowText().color()))
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, glyph)
        painter.end()
        return QIcon(pixmap)

    def _on_tray_icon_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            toggle_terminal()

    def _on_color_scheme_changed(self, _scheme=None) -> None:
        if hasattr(self, "tray_icon"):
            self.tray_icon.setIcon(self._glyph_icon(TRAY_ICON_GLYPH))

    def _create_chat_window(self) -> None:
        """Create the detached desktop ChatWindow QML window (initially hidden)."""
        chat_qml = QML_DIR / "chat_window" / "ChatWindow.qml"
        self._chat_window_component = QQmlComponent(
            self.engine, QUrl.fromLocalFile(str(chat_qml))
        )
        if self._chat_window_component.isError():
            log.error("ChatWindow QML errors: %s", self._chat_window_component.errors())
            return
        obj = self._chat_window_component.create(self.engine.rootContext())
        if obj is None:
            log.error("Failed to create ChatWindow from %s", chat_qml)
            return
        self._chat_window = obj
        if isinstance(obj, QWindow):
            self.chat_controller.attach_window_geometry(obj)
            self.aboutToQuit.connect(
                lambda: self.chat_controller.save_window_geometry_now(sync=True)
            )
            self.chat_controller.install_zoom_filter(
                obj, target_object_name="chatViewContainer"
            )

    def bind_screen_overlay(self, initial_screen_name: str):
        if self.overlay is None:
            self.overlay = ModelVisionOverlay(self.view_state.overlay_VS)
            self.overlay.hide()

        if getattr(self, "_overlay_bound", False):
            return
        self._overlay_bound = True

        self.screenAdded.connect(self._on_screen_config_changed)
        self.screenRemoved.connect(self._on_screen_config_changed)
        self.primaryScreenChanged.connect(self._on_screen_config_changed)

        screen = get_screen_by_name(initial_screen_name)
        if screen:
            self._watch_screen_geometry(screen)

        # React to capture_screen config changes (via projector → VS signal)
        self.view_state.settings_VS.capture_screen_changed.connect(
            self._on_capture_screen_changed, Qt.ConnectionType.QueuedConnection
        )

        # Bind view model to screen changes, then run initial projection
        self.app_view_model.bind_screens()
        self._project_screens()

        # Overlay follows terminal visibility
        self.terminal_state.visible_changed.connect(self._on_terminal_visible_changed)

    def _compile_screen_info(self) -> list[ScreenInfoData]:
        """Serialize current Qt screen state into plain data for the projector."""
        primary = self.primaryScreen()
        capture_name = vii.get_config().capture_screen

        # Validate capture screen — fallback to default if gone
        capture_exists = any(s.name() == capture_name for s in self.screens())
        if not capture_exists:
            fallback = vii.get_default_screen()
            capture_name = fallback.name()
            cfg = vii.get_config()
            cfg.capture_screen = capture_name
            vii.update_config(cfg)

        result = []
        for s in self.screens():
            result.append(
                ScreenInfoData(
                    name=s.name(),
                    x=s.geometry().x(),
                    y=s.geometry().y(),
                    width=s.geometry().width(),
                    height=s.geometry().height(),
                    is_primary=(s is primary),
                    is_capture=(s.name() == capture_name),
                )
            )
        return result

    def _project_screens(self) -> None:
        """Compile screen info and run the projector."""
        project_screen_layout(self._compile_screen_info(), self.view_state)

    def _watch_screen_geometry(self, screen: QScreen) -> None:
        prev = getattr(self, "_watched_screen", None)
        if prev is not None:
            try:
                prev.geometryChanged.disconnect(self._on_screen_config_changed)
            except RuntimeError:
                pass
        self._watched_screen = screen
        screen.geometryChanged.connect(self._on_screen_config_changed)

    def _on_screen_config_changed(self, *_args) -> None:
        """Single handler for all screen configuration changes."""
        self._project_screens()
        self._create_recording_overlays()
        self.app_view_model.screen_list_changed.emit()

    def _on_capture_screen_changed(self, screen_name: str) -> None:
        """React to capture_screen config change (via projector → VS signal)."""
        screen = get_screen_by_name(screen_name)
        if screen:
            self._watch_screen_geometry(screen)
        self._project_screens()

    def _on_terminal_visible_changed(self, visible: bool) -> None:
        """Sync overlay visibility with terminal visibility."""
        if self.overlay:
            if visible:
                self.overlay.show()
            else:
                self.overlay.hide()

    def _on_screen_debug_changed(self, visible: bool) -> None:
        """Show or hide the screen debug widget based on view state."""
        if visible:
            if self._screen_debug_widget is None:
                from assistant.components.screen_debug.widget import ScreenDebugWidget

                self._screen_debug_widget = ScreenDebugWidget()
            self._screen_debug_widget.show()
        else:
            if self._screen_debug_widget is not None:
                self._screen_debug_widget.hide()

    # ── Recording overlay (one per screen) ───────────────────────

    def _create_recording_overlays(self) -> None:
        """Create one RecordingOverlay QML window per screen."""
        self._destroy_recording_overlays()

        pill_qml = QML_DIR / "recording_overlay" / "RecordingOverlay.qml"
        if self._recording_overlay_component is None:
            self._recording_overlay_component = QQmlComponent(
                self.engine, QUrl.fromLocalFile(str(pill_qml))
            )
        if self._recording_overlay_component.isError():
            log.error(
                "RecordingOverlay QML errors: %s",
                self._recording_overlay_component.errors(),
            )
            return

        screen = self.primaryScreen()
        if screen is None:
            log.error("No primary screen available for RecordingOverlay")
            return
        obj = self._recording_overlay_component.create(self.engine.rootContext())
        if obj is None:
            log.error(
                "Failed to create RecordingOverlay for screen '%s'",
                screen.name(),
            )
            return
        geo = screen.geometry()
        obj.setProperty("screenX", geo.x())
        obj.setProperty("screenY", geo.y())
        obj.setProperty("screenWidth", geo.width())
        obj.setProperty("screenHeight", geo.height())
        self._recording_overlay_windows.append(obj)

    def _destroy_recording_overlays(self) -> None:
        """Destroy all recording overlay windows."""
        for obj in self._recording_overlay_windows:
            obj.setProperty("visible", False)
            obj.deleteLater()
        self._recording_overlay_windows.clear()
