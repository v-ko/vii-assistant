import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtWebEngine
import "../settings_panel"
import "../settings_modal"

Window {
    id: root
    property bool isExpanded: terminalState ? terminalState.expanded : false
    property real _screenX: appVM.primaryScreenInfo ? appVM.primaryScreenInfo.x : 0
    property real _screenY: appVM.primaryScreenInfo ? appVM.primaryScreenInfo.y : 0
    property real _screenW: appVM.primaryScreenInfo ? appVM.primaryScreenInfo.width : Screen.width
    property real _screenH: appVM.primaryScreenInfo ? appVM.primaryScreenInfo.height : Screen.height

    width: isExpanded ? _screenW : _screenW * 0.9
    height: isExpanded ? _screenH : _screenH / 2
    x: isExpanded ? _screenX : _screenX + (_screenW - width) / 2
    y: _screenY
    visible: false
    color: "transparent"
    flags: Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint

    onIsExpandedChanged: {
        if (root.visible && !slideUp.running && !slideDown.running) {
            panel.y = 0
        }
    }

    property bool _zoomBadgeVisible: false
    property int _zoomBadgePercent: 100

    // Derive system dark mode from QML palette (same pattern as Pamet AppWindow.qml)
    property bool paletteIsDark: {
        var c = palette.window
        return (c.r * 0.299 + c.g * 0.587 + c.b * 0.114) < 0.5
    }

    function _applyZoomFactor() {
        if (chatState) {
            sessionsView.zoomFactor = chatState.zoomFactor
        }
    }

    function _pushThemeToSessionsView() {
        let mode = root.paletteIsDark ? "dark" : "light"
        sessionsView.runJavaScript("window.__viiSetTheme && window.__viiSetTheme(" + JSON.stringify(mode) + ");")
        agentVisionView.runJavaScript("window.__viiSetTheme && window.__viiSetTheme(" + JSON.stringify(mode) + ");")
    }

    onPaletteIsDarkChanged: root._pushThemeToSessionsView()

    Timer {
        id: zoomBadgeTimer
        interval: 1200
        onTriggered: root._zoomBadgeVisible = false
    }

    // Clip so nothing is visible outside the window area
    Item {
        id: clipper
        anchors.fill: parent
        clip: true

        Rectangle {
            id: panel
            width: clipper.width
            height: clipper.height
            radius: root.isExpanded ? 0 : 5
            color: palette.window
            border.color: palette.mid
            border.width: root.isExpanded ? 0 : 1

            // Start fully hidden above
            y: -height

            RowLayout {
                anchors.fill: parent
                anchors.margins: 10
                spacing: 10

                // Left pane: shared desktop chat interface
                Item {
                    id: sessionsViewContainer
                    objectName: "sessionsViewContainer"
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.preferredWidth: 1
                    Layout.minimumWidth: 0

                    WebEngineView {
                        id: sessionsView
                        anchors.fill: parent
                        backgroundColor: root.paletteIsDark ? "#111318" : "#ffffff"
                        settings.forceDarkMode: root.paletteIsDark
                        settings.javascriptCanAccessClipboard: true
                        settings.javascriptCanPaste: true
                        onNavigationRequested: function(request) {
                            let targetUrl = request.url.toString()
                            if (request.isMainFrame && !targetUrl.startsWith(terminalState.sessionsUrl)) {
                                request.reject()
                                if (chatController) chatController.openInSystemBrowser(targetUrl)
                            }
                        }
                        onNewWindowRequested: function(request) {
                            if (chatController) {
                                chatController.openInSystemBrowser(request.requestedUrl.toString())
                            }
                        }
                        onLoadingChanged: function(loadReq) {
                            if (loadReq.status === WebEngineView.LoadSucceededStatus) {
                                root._applyZoomFactor()
                                root._pushThemeToSessionsView()
                            }
                        }
                        Component.onCompleted: {
                            root._applyZoomFactor()
                            var cfg = WebEngine.script()
                            cfg.name = "viiSessionsConfig"
                            cfg.sourceCode = terminalState.dockedSessionsConfigScript(root.paletteIsDark)
                            cfg.injectionPoint = WebEngineScript.DocumentCreation
                            cfg.worldId = WebEngineScript.MainWorld
                            sessionsView.userScripts.insert(cfg)
                            sessionsView.url = terminalState.sessionsUrl
                        }
                    }

                    Rectangle {
                        id: zoomBadge
                        anchors.top: parent.top
                        anchors.right: parent.right
                        anchors.topMargin: 12
                        anchors.rightMargin: 12
                        z: 10
                        enabled: false
                        radius: 6
                        color: Qt.rgba(0.09, 0.11, 0.14, 0.88)
                        border.width: 1
                        border.color: Qt.rgba(1, 1, 1, 0.16)
                        implicitWidth: zoomBadgeLabel.implicitWidth + 18
                        implicitHeight: zoomBadgeLabel.implicitHeight + 10
                        opacity: root._zoomBadgeVisible ? 1.0 : 0.0
                        visible: opacity > 0

                        Behavior on opacity {
                            NumberAnimation { duration: 150 }
                        }

                        Label {
                            id: zoomBadgeLabel
                            anchors.centerIn: parent
                            text: root._zoomBadgePercent + "%"
                            color: "#f3f4f6"
                            font.pixelSize: 12
                            font.weight: Font.Medium
                        }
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

                // Right pane: embedded Agent Vision inspector (live + SivKit archive)
                Rectangle {
                    id: agentVisionPane
                    objectName: "agentVisionPane"
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.preferredWidth: 1
                    Layout.minimumWidth: 0
                    radius: 4
                    clip: true
                    color: root.paletteIsDark ? "#0f131a" : "#f6f8fa"
                    border.color: palette.mid
                    border.width: 1

                    WebEngineView {
                        id: agentVisionView
                        anchors.fill: parent
                        anchors.margins: 1
                        backgroundColor: root.paletteIsDark ? "#0f131a" : "#f6f8fa"
                        settings.forceDarkMode: false
                        onNavigationRequested: function(request) {
                            let targetUrl = request.url.toString()
                            if (request.isMainFrame && !targetUrl.startsWith(terminalState.agentVisionUrl)) {
                                request.reject()
                                if (chatController) chatController.openInSystemBrowser(targetUrl)
                            }
                        }
                        onNewWindowRequested: function(request) {
                            if (chatController) {
                                chatController.openInSystemBrowser(request.requestedUrl.toString())
                            }
                        }
                        onLoadingChanged: function(loadReq) {
                            if (loadReq.status === WebEngineView.LoadSucceededStatus) {
                                root._pushThemeToSessionsView()
                            }
                        }
                        url: terminalState ? terminalState.agentVisionUrl : ""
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

    Shortcut {
        sequences: ["Ctrl++", "Ctrl+=", "Ctrl+Shift+=", "Ctrl+Shift++"]
        onActivated: if (chatController) chatController.zoomIn()
    }

    Shortcut {
        sequences: ["Ctrl+-", "Ctrl+Shift+-", "Ctrl+Shift+_"]
        onActivated: if (chatController) chatController.zoomOut()
    }

    Shortcut {
        sequences: ["Ctrl+0"]
        autoRepeat: false
        onActivated: if (chatController) chatController.resetZoom()
    }

    Shortcut {
        sequences: ["Ctrl+Shift+M", "F11"]
        autoRepeat: false
        onActivated: if (terminalState) terminalState.toggleExpanded()
    }

    // ── React to view state changes ─────────────────────────────
    Connections {
        target: chatState ?? null

        function onZoomFactorChanged() {
            root._applyZoomFactor()
        }

        function onZoomFeedbackRequested(factor) {
            if (!root.visible) return
            root._zoomBadgePercent = Math.round(factor * 100)
            root._zoomBadgeVisible = true
            zoomBadgeTimer.restart()
        }
    }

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
