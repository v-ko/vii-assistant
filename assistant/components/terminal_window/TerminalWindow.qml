import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtWebEngine
import "../settings_panel"
import "../settings_modal"

Window {
    id: root
    width: appVM.primaryScreenInfo ? appVM.primaryScreenInfo.width * 0.9 : Screen.width * 0.9
    height: appVM.primaryScreenInfo ? appVM.primaryScreenInfo.height / 2 : Screen.height / 2
    x: appVM.primaryScreenInfo ? appVM.primaryScreenInfo.x + (appVM.primaryScreenInfo.width - width) / 2 : (Screen.width - width) / 2
    y: appVM.primaryScreenInfo ? appVM.primaryScreenInfo.y : 0
    visible: false
    color: "transparent"
    flags: Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint

    // Clip so nothing is visible outside the window area
    Item {
        id: clipper
        anchors.fill: parent
        clip: true

        Rectangle {
            id: panel
            width: clipper.width
            height: clipper.height
            radius: 5
            color: palette.window
            border.color: palette.mid
            border.width: 1

            // Start fully hidden above
            y: -height

            RowLayout {
                anchors.fill: parent
                anchors.margins: 10
                spacing: 10

                // Left pane: shared desktop chat interface
                WebEngineView {
                    id: sessionsView
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.preferredWidth: 1
                    Layout.minimumWidth: 0
                    backgroundColor: "#111318"
                    onNavigationRequested: function(request) {
                        if (!request.url.toString().startsWith(terminalState.sessionsUrl)) {
                            request.reject()
                        }
                    }
                    Component.onCompleted: {
                        var cfg = WebEngine.script()
                        cfg.name = "viiSessionsConfig"
                        cfg.sourceCode = terminalState.sessionsConfigScript
                        cfg.injectionPoint = WebEngineScript.DocumentCreation
                        cfg.worldId = WebEngineScript.MainWorld
                        sessionsView.userScripts.insert(cfg)
                        sessionsView.url = terminalState.sessionsUrl
                    }
                }

                // Middle sliver: compact vertical action rail
                SettingsPanel {
                    Layout.fillHeight: true
                    Layout.preferredWidth: 132
                    Layout.minimumWidth: 120
                    Layout.maximumWidth: 148
                    onOpenShareScreen: shareScreenPopup.open()
                    onOpenDebug: debugPopup.open()
                }

                // Right pane: reserved Agent Vision panel (empty placeholder for now)
                Rectangle {
                    id: agentVisionPlaceholder
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.preferredWidth: 1
                    Layout.minimumWidth: 0
                    radius: 4
                    color: "#111318"
                    border.color: palette.mid
                    border.width: 1

                    Label {
                        anchors.centerIn: parent
                        text: "Agent Vision"
                        color: "#555b66"
                        font.pixelSize: 13
                    }
                }
            }

            // Modals / Popups
            SettingsModal {
                id: settingsModalPopup
            }

            ShareScreenPopup {
                id: shareScreenPopup
            }

            DebugPopup {
                id: debugPopup
            }
        }
    }

    // ── Explicit animations ─────────────────────────────────────
    NumberAnimation {
        id: slideDown
        target: panel
        property: "y"
        to: 0
        duration: 300
        easing.type: Easing.OutCubic
    }

    NumberAnimation {
        id: slideUp
        target: panel
        property: "y"
        to: -panel.height
        duration: 300
        easing.type: Easing.OutCubic
        onFinished: {
            root.visible = false
        }
    }

    // ── Keyboard handling ───────────────────────────────────────
    Shortcut {
        sequence: "Escape"
        // Let popups handle Escape (CloseOnEscape) when open
        enabled: !settingsModalPopup.visible && !shareScreenPopup.visible && !debugPopup.visible
        onActivated: appVM.hideTerminal()
    }

    // ── React to view state visibility changes ──────────────────
    Connections {
        target: terminalState
        function onVisible_changed(vis) {
            if (vis) {
                panel.y = -panel.height
                root.visible = true
                root.raise()
                root.requestActivate()
                slideDown.start()
            } else {
                slideUp.start()
            }
        }
    }
}
