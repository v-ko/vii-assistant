import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Window
import QtWebEngine

ApplicationWindow {
    id: root
    width: 720
    height: 840
    minimumWidth: 380
    minimumHeight: 420
    visible: false
    title: chatState ? chatState.windowTitle : "Vii Chat"

    property bool _zoomBadgeVisible: false
    property int _zoomBadgePercent: 100

    // Derive system dark mode from QML palette (same pattern as Pamet AppWindow.qml)
    property bool paletteIsDark: {
        var c = palette.window
        return (c.r * 0.299 + c.g * 0.587 + c.b * 0.114) < 0.5
    }

    function _activeWebView() {
        return webViewLoader.item
    }

    function _applyZoomFactor() {
        let v = _activeWebView()
        if (v && chatState) {
            v.zoomFactor = chatState.zoomFactor
        }
    }

    function _pushThemeToWebView() {
        let v = _activeWebView()
        if (!v) return
        let mode = root.paletteIsDark ? "dark" : "light"
        v.runJavaScript("window.__viiSetTheme && window.__viiSetTheme(" + JSON.stringify(mode) + ");")
    }

    function _raiseWindow() {
        if (!chatController || !chatController.showOrRaiseChatWindow()) {
            if (root.visibility === Window.Minimized) {
                root.showNormal()
            } else {
                root.show()
            }
            root.raise()
            root.requestActivate()
        }
        let v = _activeWebView()
        if (v) v.forceActiveFocus()
    }

    onPaletteIsDarkChanged: root._pushThemeToWebView()

    onClosing: function(close) {
        // Closing the detached chat window docks the chat back into Vii's terminal
        if (chatState && chatState.poppedOut) {
            close.accepted = false
            if (chatController) chatController.dockChat()
        }
    }

    Timer {
        id: zoomBadgeTimer
        interval: 1200
        onTriggered: root._zoomBadgeVisible = false
    }

    Connections {
        target: chatState ?? null

        function onPoppedOutChanged(popped) {
            if (popped) {
                root._raiseWindow()
            } else {
                if (chatController) chatController.saveWindowGeometryNow()
                devToolsView.visible = false
                root.hide()
            }
        }

        function onRaiseRequested() {
            if (chatState && chatState.poppedOut) {
                root._raiseWindow()
            }
        }

        function onDevToolsVisibleChanged(visible) {
            let v = root._activeWebView()
            if (visible) {
                if (v) v.devToolsView = devToolsView
                devToolsView.visible = true
            } else {
                devToolsView.visible = false
                if (v) v.devToolsView = null
            }
        }

        function onZoomFactorChanged() {
            root._applyZoomFactor()
        }

        function onZoomFeedbackRequested(factor) {
            root._zoomBadgePercent = Math.round(factor * 100)
            root._zoomBadgeVisible = true
            zoomBadgeTimer.restart()
        }
    }

    Shortcut {
        sequences: ["F12", "Ctrl+Shift+I"]
        onActivated: if (chatController) chatController.toggleDevTools()
    }

    Shortcut {
        sequences: ["Ctrl+R", "F5"]
        onActivated: {
            let v = root._activeWebView()
            if (v) v.reload()
        }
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

    SplitView {
        id: contentSplit
        anchors.fill: parent
        orientation: Qt.Vertical

        Item {
            id: chatViewContainer
            objectName: "chatViewContainer"
            SplitView.fillWidth: true
            SplitView.fillHeight: true

            Loader {
                id: webViewLoader
                anchors.fill: parent
                active: Boolean(chatState && chatState.poppedOut)
                sourceComponent: WebEngineView {
                    id: webView
                    backgroundColor: root.paletteIsDark ? "#111318" : "#ffffff"
                    settings.forceDarkMode: root.paletteIsDark
                    settings.javascriptCanAccessClipboard: true
                    settings.javascriptCanPaste: true

                    Component.onCompleted: {
                        if (chatState) {
                            webView.zoomFactor = chatState.zoomFactor
                        }
                        var cfg = WebEngine.script()
                        cfg.name = "viiSessionsWindowConfig"
                        cfg.sourceCode = terminalState.windowSessionsConfigScript(root.paletteIsDark)
                        cfg.injectionPoint = WebEngineScript.DocumentCreation
                        cfg.worldId = WebEngineScript.MainWorld
                        webView.userScripts.insert(cfg)
                        webView.url = terminalState.sessionsWindowUrl
                    }

                    onLoadingChanged: function(loadReq) {
                        if (loadReq.status === WebEngineView.LoadSucceededStatus) {
                            if (chatState) {
                                webView.zoomFactor = chatState.zoomFactor
                            }
                            root._pushThemeToWebView()
                            webView.forceActiveFocus()
                        }
                    }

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

                    onTitleChanged: {
                        if (chatController) {
                            chatController.updateTitle(title)
                        }
                    }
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

        WebEngineView {
            id: devToolsView
            objectName: "devToolsView"
            SplitView.fillWidth: true
            SplitView.preferredHeight: contentSplit.height / 3
            visible: false
            onWindowCloseRequested: if (chatController) chatController.toggleDevTools()
        }
    }
}
