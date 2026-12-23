import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs

Popup {
    id: settingsModal
    modal: true
    focus: true
    anchors.centerIn: parent
    width: parent.width * 0.7
    height: parent.height * 0.8
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

    onClosed: { if (settingsModalVM) settingsModalVM.hide() }

    Connections {
        target: settingsModalVM
        function onVisible_changed() {
            if (settingsModalVM.visible)
                settingsModal.open()
            else
                settingsModal.close()
        }
    }

    background: Rectangle {
        color: palette.window
        border.color: palette.mid
        border.width: 1
        radius: 8
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Sidebar ──
        Rectangle {
            Layout.fillHeight: true
            Layout.preferredWidth: 160
            color: palette.alternateBase
            radius: 8

            // Square off right corners
            Rectangle {
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                width: parent.radius
                color: parent.color
            }

            ListView {
                id: sectionList
                anchors.fill: parent
                anchors.margins: 8
                anchors.topMargin: 16
                boundsBehavior: Flickable.StopAtBounds
                model: ["General", "Server & Models", "Transcription", "Phone"]
                currentIndex: 0

                delegate: ItemDelegate {
                    width: sectionList.width
                    text: modelData
                    highlighted: ListView.isCurrentItem
                    onClicked: sectionList.currentIndex = index
                }
            }
        }

        // ── Content area ──
        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.margins: 20
            currentIndex: sectionList.currentIndex

            // ── General section ──
            ColumnLayout {
                spacing: 16

                Label {
                    text: "General"
                    font.pixelSize: 18
                    font.bold: true
                    color: palette.text
                }

                Label {
                    text: "Application configuration and local session storage."
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                    color: palette.text
                }

                RowLayout {
                    spacing: 10

                    Button {
                        text: "Open sessions folder"
                        onClicked: appVM.openSessionsFolder()
                    }

                    Button {
                        text: "Open app config"
                        onClicked: appVM.openAppConfig()
                    }

                    Button {
                        text: "Open logs folder"
                        onClicked: appVM.openLogsFolder()
                    }
                }

                // ── Global Hotkeys (Windows only) ──
                ColumnLayout {
                    visible: settingsModalVM && settingsModalVM.globalHotkeysSupported
                    Layout.fillWidth: true
                    spacing: 10

                    Rectangle {
                        Layout.fillWidth: true
                        height: 1
                        color: palette.mid
                        opacity: 0.4
                    }

                    Label {
                        text: "Global Hotkeys"
                        font.pixelSize: 15
                        font.bold: true
                        color: palette.text
                    }

                    Label {
                        text: "System-wide shortcuts (e.g. Ctrl+Alt+R, Alt+Shift+T, F9). Leave blank to disable."
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                        font.pixelSize: 12
                        color: palette.text
                        opacity: 0.8
                    }

                    Repeater {
                        model: [
                            { action: "toggle_recording", label: "Toggle Recording:", placeholder: "e.g. Ctrl+Space" },
                            { action: "toggle_terminal", label: "Toggle Terminal:", placeholder: "e.g. Alt+`" },
                            { action: "snippet", label: "Snippet Tool:", placeholder: "e.g. Ctrl+Q" }
                        ]

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8

                                Label {
                                    text: modelData.label
                                    Layout.preferredWidth: 130
                                    color: palette.text
                                }

                                TextField {
                                    id: hotkeyField
                                    Layout.fillWidth: true
                                    placeholderText: modelData.placeholder
                                    text: settingsModalVM && settingsModalVM.hotkeyBindings
                                          ? (settingsModalVM.hotkeyBindings[modelData.action] || "")
                                          : ""
                                    onAccepted: if (settingsModalVM) settingsModalVM.setHotkey(modelData.action, text)
                                }

                                Button {
                                    text: "Apply"
                                    onClicked: if (settingsModalVM) settingsModalVM.setHotkey(modelData.action, hotkeyField.text)
                                }
                            }

                            Label {
                                property string err: settingsModalVM && settingsModalVM.hotkeyErrors
                                                     ? (settingsModalVM.hotkeyErrors[modelData.action] || "")
                                                     : ""
                                visible: err !== ""
                                text: err
                                font.pixelSize: 11
                                color: "#f44336"
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                    }
                }

                Item { Layout.fillHeight: true }
            }

            // ── Server & Models section ──
            ScrollView {
                id: modelsScroll
                contentWidth: availableWidth

                ColumnLayout {
                    id: serverModelsCol
                    width: modelsScroll.availableWidth
                    spacing: 16

                    readonly property string serverMode: settingsModalVM ? settingsModalVM.inferenceServerMode : "local"
                    readonly property bool isLocalMode: serverMode === "local"
                    readonly property string savedRemoteUrl: settingsModalVM ? settingsModalVM.inferenceServerUrl : ""
                    readonly property string activeUrl: settingsModalVM ? settingsModalVM.activeServerUrl : ""
                    readonly property bool serverConnected: inferenceStatusVS ? inferenceStatusVS.connected : false
                    readonly property bool missingRemoteUrl: !isLocalMode && savedRemoteUrl === ""

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10

                        Label {
                            text: "Server & Models"
                            font.pixelSize: 18
                            font.bold: true
                            color: palette.text
                            Layout.fillWidth: true
                        }

                        Button {
                            text: "Refresh"
                            onClicked: if (settingsModalVM) settingsModalVM.refreshAsrModels()
                        }
                    }

                    // ── Inference Server Card ──
                    Rectangle {
                        id: inferenceServerCard
                        Layout.fillWidth: true
                        implicitHeight: serverCardCol.implicitHeight + 24
                        radius: 8
                        color: palette.alternateBase
                        border.color: palette.mid
                        border.width: 1

                        ColumnLayout {
                            id: serverCardCol
                            anchors.fill: parent
                            anchors.margins: 12
                            spacing: 12

                            // Header + live connection pill
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8

                                Label {
                                    text: "Inference Server"
                                    font.pixelSize: 14
                                    font.bold: true
                                    color: palette.text
                                    Layout.fillWidth: true
                                }

                                Rectangle {
                                    radius: 10
                                    implicitHeight: 22
                                    implicitWidth: statusPillRow.implicitWidth + 16
                                    color: palette.window
                                    border.color: {
                                        if (serverModelsCol.missingRemoteUrl) return "#FFA726"
                                        return serverModelsCol.serverConnected ? "#4CAF50" : "#f44336"
                                    }
                                    border.width: 1

                                    RowLayout {
                                        id: statusPillRow
                                        anchors.centerIn: parent
                                        spacing: 6

                                        Rectangle {
                                            width: 7
                                            height: 7
                                            radius: 4
                                            color: {
                                                if (serverModelsCol.missingRemoteUrl) return "#FFA726"
                                                return serverModelsCol.serverConnected ? "#4CAF50" : "#f44336"
                                            }
                                        }

                                        Label {
                                            font.pixelSize: 11
                                            font.bold: true
                                            color: {
                                                if (serverModelsCol.missingRemoteUrl) return "#FFA726"
                                                return serverModelsCol.serverConnected ? "#4CAF50" : "#f44336"
                                            }
                                            text: {
                                                if (serverModelsCol.missingRemoteUrl) return "Remote URL required"
                                                let stateTxt = serverModelsCol.serverConnected ? "Connected" : "Disconnected"
                                                let host = serverModelsCol.activeUrl ? serverModelsCol.activeUrl.replace(/^https?:\/\//, "") : ""
                                                return host ? (stateTxt + " · " + host) : stateTxt
                                            }
                                        }
                                    }
                                }
                            }

                            // 3-way segmented mode switch: Local | Remote | Auto (disabled)
                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: 36
                                radius: 6
                                color: palette.window
                                border.color: palette.mid
                                border.width: 1

                                RowLayout {
                                    anchors.fill: parent
                                    anchors.margins: 3
                                    spacing: 3

                                    // Local segment
                                    Rectangle {
                                        id: localSeg
                                        readonly property bool selected: serverModelsCol.isLocalMode
                                        Layout.fillWidth: true
                                        Layout.fillHeight: true
                                        radius: 4
                                        color: selected
                                               ? palette.highlight
                                               : (localSegMouse.containsMouse ? palette.alternateBase : "transparent")

                                        Label {
                                            anchors.centerIn: parent
                                            text: "Local"
                                            font.bold: localSeg.selected
                                            color: localSeg.selected ? palette.highlightedText : palette.text
                                        }

                                        MouseArea {
                                            id: localSegMouse
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                if (settingsModalVM) settingsModalVM.setInferenceServerMode("local")
                                            }
                                        }

                                        ToolTip.visible: localSegMouse.containsMouse
                                        ToolTip.delay: 400
                                        ToolTip.text: "Run Vii's built-in local inference subprocess on this machine"
                                    }

                                    // Remote segment
                                    Rectangle {
                                        id: remoteSeg
                                        readonly property bool selected: !serverModelsCol.isLocalMode
                                        Layout.fillWidth: true
                                        Layout.fillHeight: true
                                        radius: 4
                                        color: selected
                                               ? palette.highlight
                                               : (remoteSegMouse.containsMouse ? palette.alternateBase : "transparent")

                                        Label {
                                            anchors.centerIn: parent
                                            text: "Remote"
                                            font.bold: remoteSeg.selected
                                            color: remoteSeg.selected ? palette.highlightedText : palette.text
                                        }

                                        MouseArea {
                                            id: remoteSegMouse
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                if (settingsModalVM) settingsModalVM.setInferenceServerMode("remote")
                                                if (!inferenceServerUrlField.text.trim()) {
                                                    inferenceServerUrlField.forceActiveFocus()
                                                }
                                            }
                                        }

                                        ToolTip.visible: remoteSegMouse.containsMouse
                                        ToolTip.delay: 400
                                        ToolTip.text: "Connect to an external vii-inference server URL"
                                    }

                                    // Auto segment (placeholder, grayed out with tooltip)
                                    Item {
                                        id: autoSegWrapper
                                        Layout.fillWidth: true
                                        Layout.fillHeight: true

                                        Rectangle {
                                            anchors.fill: parent
                                            radius: 4
                                            color: "transparent"
                                            opacity: 0.42

                                            Label {
                                                anchors.centerIn: parent
                                                text: "Auto"
                                                color: palette.text
                                            }
                                        }

                                        MouseArea {
                                            id: autoSegMouse
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.ForbiddenCursor
                                            // Intentionally no-op until auto failover is implemented.
                                        }

                                        ToolTip.visible: autoSegMouse.containsMouse
                                        ToolTip.delay: 200
                                        ToolTip.text: "Not implemented yet — automatically fall back to the local server when the remote server is down."
                                    }
                                }
                            }

                            // Local mode details (saved remote URL preserved & visible as a quiet hint)
                            ColumnLayout {
                                visible: serverModelsCol.isLocalMode
                                Layout.fillWidth: true
                                spacing: 4

                                Label {
                                    text: "Managed automatically by Vii as a background subprocess."
                                    font.pixelSize: 12
                                    color: palette.text
                                    opacity: 0.8
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                Label {
                                    visible: serverModelsCol.savedRemoteUrl !== ""
                                    text: "Saved remote URL: " + serverModelsCol.savedRemoteUrl
                                    font.pixelSize: 11
                                    color: palette.text
                                    opacity: 0.65
                                    elide: Text.ElideMiddle
                                    Layout.fillWidth: true
                                }
                            }

                            // Remote mode details (inline URL editor + Apply)
                            ColumnLayout {
                                visible: !serverModelsCol.isLocalMode
                                Layout.fillWidth: true
                                spacing: 6

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 8

                                    TextField {
                                        id: inferenceServerUrlField
                                        Layout.fillWidth: true
                                        placeholderText: "http://desk:8008"
                                        text: settingsModalVM ? settingsModalVM.inferenceServerUrl : ""
                                        onAccepted: {
                                            if (settingsModalVM) settingsModalVM.setInferenceServerUrl(text)
                                        }
                                    }

                                    Button {
                                        readonly property string normalizedInput: inferenceServerUrlField.text.trim().replace(/\/+$/, "")
                                        readonly property bool hasChanges: normalizedInput !== serverModelsCol.savedRemoteUrl
                                        text: hasChanges ? "Apply" : "Reconnect"
                                        enabled: normalizedInput !== "" || hasChanges
                                        highlighted: hasChanges
                                        onClicked: {
                                            if (settingsModalVM) settingsModalVM.setInferenceServerUrl(inferenceServerUrlField.text)
                                        }
                                    }
                                }

                                Label {
                                    text: serverModelsCol.missingRemoteUrl
                                          ? "Enter a remote vii-inference server URL and click Apply to connect."
                                          : "Connects to your external vii-inference server. The built-in local server is stopped while in Remote mode."
                                    font.pixelSize: 11
                                    color: serverModelsCol.missingRemoteUrl ? "#FFA726" : palette.text
                                    opacity: serverModelsCol.missingRemoteUrl ? 1.0 : 0.72
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }
                            }
                        }
                    }

                    // Contextual divider showing which server the models below belong to
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10

                        Rectangle {
                            Layout.fillWidth: true
                            height: 1
                            color: palette.mid
                            opacity: 0.5
                        }

                        Label {
                            font.pixelSize: 11
                            font.bold: true
                            color: palette.text
                            opacity: 0.65
                            text: {
                                if (serverModelsCol.isLocalMode) return "MODELS ON LOCAL SERVER"
                                let host = serverModelsCol.activeUrl ? serverModelsCol.activeUrl.replace(/^https?:\/\//, "") : ""
                                return host ? ("MODELS ON " + host.toUpperCase()) : "MODELS ON REMOTE SERVER"
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            height: 1
                            color: palette.mid
                            opacity: 0.5
                        }
                    }

                    // ── General VLM / Chat Card (model selector + llama-server runtime) ──
                    Rectangle {
                        id: vlmCard
                        readonly property var rt: settingsModalVM && settingsModalVM.llamaRuntime ? settingsModalVM.llamaRuntime : ({})
                        readonly property bool hasData: !!rt.name
                        readonly property bool downloadable: !!rt.downloadable
                        readonly property string rtState: rt.state || "not_installed"
                        readonly property bool installed: rtState === "installed"
                        readonly property string rtError: (settingsModalVM ? settingsModalVM.llamaRuntimeErrorMessage : "") || rt.error_message || ""

                        Layout.fillWidth: true
                        implicitHeight: vlmCardCol.implicitHeight + 24
                        radius: 8
                        color: palette.alternateBase
                        border.color: palette.mid
                        border.width: 1

                        ColumnLayout {
                            id: vlmCardCol
                            anchors.fill: parent
                            anchors.margins: 12
                            spacing: 10

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8

                                Label {
                                    text: "General VLM / Chat"
                                    font.pixelSize: 14
                                    font.bold: true
                                    color: palette.text
                                    Layout.fillWidth: true
                                }

                                Label {
                                    font.pixelSize: 12
                                    font.bold: inferenceStatusVS && (inferenceStatusVS.model_state === "loaded" || inferenceStatusVS.model_state === "loading")
                                    text: {
                                        if (!inferenceStatusVS) return "Unknown"
                                        let state = inferenceStatusVS.model_state
                                        let key = inferenceStatusVS.model_key
                                        if (state === "loaded" && key) return "Loaded · " + key
                                        if (state === "loading") return "Loading..."
                                        if (state === "unloaded") return "Unloaded"
                                        return "Unknown"
                                    }
                                    color: {
                                        if (!inferenceStatusVS) return "#888"
                                        let state = inferenceStatusVS.model_state
                                        if (state === "loaded") return "#4CAF50"
                                        if (state === "loading") return "#FFA726"
                                        return "#888"
                                    }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 10

                                ComboBox {
                                    id: settingsModelCombo
                                    Layout.fillWidth: true
                                    model: ListModel { id: settingsModelList }
                                    textRole: "displayName"
                                    valueRole: "key"

                                    function reloadModels() {
                                        let models = appVM.getAvailableModels()
                                        settingsModelList.clear()
                                        for (let i = 0; i < models.length; i++) {
                                            settingsModelList.append(models[i])
                                        }
                                        syncSelectedModel()
                                    }

                                    function syncSelectedModel() {
                                        if (!settingsState) return
                                        for (let j = 0; j < settingsModelList.count; j++) {
                                            if (settingsModelList.get(j).key === settingsState.selected_model) {
                                                settingsModelCombo.currentIndex = j
                                                return
                                            }
                                        }
                                    }

                                    Component.onCompleted: reloadModels()

                                    Connections {
                                        target: settingsState
                                        function onSelected_model_changed() {
                                            settingsModelCombo.syncSelectedModel()
                                        }
                                    }

                                    Connections {
                                        target: inferenceStatusVS
                                        function onPytorch_available_changed() {
                                            settingsModelCombo.reloadModels()
                                        }
                                        function onConnected_changed() {
                                            settingsModelCombo.reloadModels()
                                        }
                                    }
                                }

                                Button {
                                    text: "Load model"
                                    enabled: settingsModelList.count > 0 && settingsModelCombo.currentIndex >= 0
                                    onClicked: {
                                        let item = settingsModelList.get(settingsModelCombo.currentIndex)
                                        if (item) appVM.setModel(item.key)
                                    }
                                }
                            }

                            Rectangle {
                                Layout.fillWidth: true
                                height: 1
                                color: palette.mid
                                opacity: 0.35
                            }

                            // Nested llama-server runtime status strip
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 6

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 8

                                    Label {
                                        text: vlmCard.downloadable
                                              ? "Runtime · llama-server (Vulkan)"
                                              : "Runtime · llama-server"
                                        font.pixelSize: 12
                                        font.bold: true
                                        color: palette.text
                                        opacity: 0.9
                                        Layout.fillWidth: true
                                        elide: Text.ElideRight
                                    }

                                    Label {
                                        text: {
                                            if (!vlmCard.hasData) return "Unavailable"
                                            if (vlmCard.rtState === "downloading") {
                                                let pct = Math.round((vlmCard.rt.download_progress || 0) * 100)
                                                return "Downloading " + pct + "%"
                                            }
                                            if (vlmCard.installed) {
                                                let ver = vlmCard.rt.installed_version || vlmCard.rt.version || ""
                                                if (vlmCard.rt.source === "managed")
                                                    return ver ? ("Installed · " + ver) : "Installed"
                                                return "System package"
                                            }
                                            if (vlmCard.rtState === "error") return "Error"
                                            return vlmCard.downloadable ? "Not installed" : "Not found on PATH"
                                        }
                                        font.pixelSize: 12
                                        font.bold: vlmCard.installed || vlmCard.rtState === "downloading"
                                        color: {
                                            if (vlmCard.rtState === "downloading") return "#FFA726"
                                            if (vlmCard.installed) return "#4CAF50"
                                            if (vlmCard.rtState === "error") return "#f44336"
                                            return palette.text
                                        }
                                    }
                                }

                                Label {
                                    visible: !vlmCard.hasData
                                    text: "Connect to an inference server to inspect llama-server runtime availability."
                                    font.pixelSize: 11
                                    color: palette.text
                                    opacity: 0.7
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                Label {
                                    visible: vlmCard.hasData && vlmCard.downloadable
                                    text: {
                                        let ver = vlmCard.rt.installed_version || vlmCard.rt.version || ""
                                        let sz = vlmCard.rt.approx_size_mb || 0
                                        if (vlmCard.installed && vlmCard.rt.executable_path)
                                            return "Vulkan GPU runtime (" + ver + ") · " + vlmCard.rt.executable_path
                                        return "Official llama.cpp Vulkan build (" + ver + ", ~" + sz + " MB). Required to run local GGUF VLMs."
                                    }
                                    font.pixelSize: 11
                                    color: palette.text
                                    opacity: 0.75
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                Label {
                                    visible: vlmCard.hasData && !vlmCard.downloadable
                                    text: vlmCard.installed
                                          ? ("Using system binary: " + (vlmCard.rt.executable_path || "llama-server"))
                                          : (vlmCard.rt.install_hint || "Install llama.cpp / llama-server via your system package manager so 'llama-server' is on PATH.")
                                    font.pixelSize: 11
                                    color: palette.text
                                    opacity: 0.75
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                ColumnLayout {
                                    visible: vlmCard.rtState === "downloading"
                                    Layout.fillWidth: true
                                    spacing: 4

                                    ProgressBar {
                                        Layout.fillWidth: true
                                        from: 0.0
                                        to: 1.0
                                        value: vlmCard.rt.download_progress || 0.0
                                        indeterminate: (vlmCard.rt.total_bytes || 0) <= 0
                                    }

                                    Label {
                                        text: {
                                            let dlMb = ((vlmCard.rt.downloaded_bytes || 0) / 1048576).toFixed(1)
                                            let totMb = ((vlmCard.rt.total_bytes || 0) / 1048576).toFixed(1)
                                            if ((vlmCard.rt.total_bytes || 0) > 0)
                                                return dlMb + " / " + totMb + " MiB"
                                            return "Starting download..."
                                        }
                                        font.pixelSize: 11
                                        color: palette.text
                                        opacity: 0.75
                                        Layout.fillWidth: true
                                    }
                                }

                                Label {
                                    visible: vlmCard.rtError !== ""
                                    text: vlmCard.rtError
                                    font.pixelSize: 11
                                    color: "#f44336"
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                RowLayout {
                                    visible: vlmCard.hasData && vlmCard.downloadable
                                    Layout.fillWidth: true
                                    spacing: 8

                                    Button {
                                        text: vlmCard.rtState === "error" ? "Retry Download" : "Download Vulkan Runtime"
                                        visible: !vlmCard.installed && vlmCard.rtState !== "downloading"
                                        onClicked: settingsModalVM.downloadLlamaRuntime()
                                    }

                                    Button {
                                        text: "Cancel"
                                        visible: vlmCard.rtState === "downloading"
                                        onClicked: settingsModalVM.cancelLlamaRuntimeDownload()
                                    }

                                    Button {
                                        text: "Delete"
                                        visible: vlmCard.installed && vlmCard.rt.source === "managed" && vlmCard.rtState !== "downloading"
                                        onClicked: settingsModalVM.deleteLlamaRuntime()
                                    }

                                    Item { Layout.fillWidth: true }
                                }
                            }
                        }
                    }

                    // ── Speech-to-Text (ASR) ──
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8

                        Label {
                            text: "Speech-to-Text (ASR)"
                            font.pixelSize: 14
                            font.bold: true
                            color: palette.text
                            Layout.fillWidth: true
                        }

                        Label {
                            text: settingsModalVM && settingsModalVM.asrActiveModel
                                  ? "Active: " + settingsModalVM.asrActiveModel
                                  : "Active: none"
                            color: settingsModalVM && settingsModalVM.asrActiveModel ? "#4CAF50" : "#888"
                            font.pixelSize: 12
                        }
                    }

                    Label {
                        text: "Download models onto the active inference server, then set one active for desktop dictation, phone calls, and file transcription."
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                        font.pixelSize: 12
                        color: palette.text
                        opacity: 0.8
                    }

                    Label {
                        visible: settingsModalVM && settingsModalVM.asrErrorMessage !== ""
                        text: settingsModalVM ? settingsModalVM.asrErrorMessage : ""
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                        color: "#f44336"
                    }

                    Label {
                        visible: !settingsModalVM || settingsModalVM.asrModels.length === 0
                        text: "No ASR models reported yet. Check that the inference server is reachable and click Refresh."
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                        color: palette.text
                        opacity: 0.65
                    }

                    Repeater {
                        model: settingsModalVM ? settingsModalVM.asrModels : []

                        delegate: Rectangle {
                            required property var modelData
                            readonly property string dlState: modelData.download_state || "not_downloaded"
                            readonly property bool isActive: !!modelData.active
                            readonly property bool isActivating: settingsModalVM && settingsModalVM.asrActivatingModel === modelData.key
                            readonly property bool busyActivating: settingsModalVM && settingsModalVM.asrActivatingModel !== ""
                            readonly property string itemError: modelData.download_error || modelData.runtime_error || ""

                            Layout.fillWidth: true
                            implicitHeight: asrCardCol.implicitHeight + 20
                            radius: 8
                            color: palette.alternateBase
                            border.color: isActive ? "#4CAF50" : palette.mid
                            border.width: isActive ? 2 : 1

                            ColumnLayout {
                                id: asrCardCol
                                anchors.fill: parent
                                anchors.margins: 10
                                spacing: 6

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 8

                                    Label {
                                        text: modelData.display_name || modelData.key
                                        font.bold: true
                                        color: palette.text
                                        Layout.fillWidth: true
                                        elide: Text.ElideRight
                                    }

                                    Label {
                                        text: {
                                            if (isActivating) return "Loading..."
                                            if (isActive && modelData.runtime_state === "loaded") return "Active · Loaded"
                                            if (isActive) return "Active"
                                            if (dlState === "downloading") {
                                                let pct = Math.round((modelData.download_progress || 0) * 100)
                                                return "Downloading " + pct + "%"
                                            }
                                            if (dlState === "downloaded") return "Downloaded"
                                            if (dlState === "error") return "Error"
                                            return "Not downloaded"
                                        }
                                        font.pixelSize: 12
                                        font.bold: isActive || isActivating || dlState === "downloading"
                                        color: {
                                            if (isActivating || dlState === "downloading") return "#FFA726"
                                            if (isActive) return "#4CAF50"
                                            if (dlState === "error") return "#f44336"
                                            return palette.text
                                        }
                                    }
                                }

                                Label {
                                    text: {
                                        let sizeLabel = modelData.disk_size_bytes > 0
                                            ? Math.round(modelData.disk_size_bytes / 1048576) + " MiB on disk"
                                            : "~" + (modelData.approx_size_mb || 0) + " MB"
                                        let langs = modelData.languages || ""
                                        return langs ? (langs + " · " + sizeLabel) : sizeLabel
                                    }
                                    font.pixelSize: 11
                                    color: palette.text
                                    opacity: 0.75
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                Label {
                                    visible: !!modelData.description
                                    text: modelData.description || ""
                                    font.pixelSize: 11
                                    color: palette.text
                                    opacity: 0.7
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                ColumnLayout {
                                    visible: dlState === "downloading"
                                    Layout.fillWidth: true
                                    spacing: 4

                                    ProgressBar {
                                        Layout.fillWidth: true
                                        from: 0.0
                                        to: 1.0
                                        value: modelData.download_progress || 0.0
                                        indeterminate: (modelData.total_bytes || 0) <= 0
                                    }

                                    Label {
                                        text: {
                                            let cur = modelData.current_file || ""
                                            let dlMb = ((modelData.downloaded_bytes || 0) / 1048576).toFixed(1)
                                            let totMb = ((modelData.total_bytes || 0) / 1048576).toFixed(1)
                                            if ((modelData.total_bytes || 0) > 0)
                                                return cur + " (" + dlMb + " / " + totMb + " MiB)"
                                            return cur ? ("Downloading " + cur + "...") : "Starting download..."
                                        }
                                        font.pixelSize: 11
                                        color: palette.text
                                        opacity: 0.75
                                        elide: Text.ElideMiddle
                                        Layout.fillWidth: true
                                    }
                                }

                                Label {
                                    visible: itemError !== ""
                                    text: itemError
                                    font.pixelSize: 11
                                    color: "#f44336"
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 8

                                    Button {
                                        text: dlState === "error" ? "Retry Download" : "Download"
                                        visible: dlState === "not_downloaded" || dlState === "error"
                                        onClicked: settingsModalVM.downloadAsrModel(modelData.key)
                                    }

                                    Button {
                                        text: "Cancel"
                                        visible: dlState === "downloading"
                                        onClicked: settingsModalVM.cancelAsrDownload(modelData.key)
                                    }

                                    Button {
                                        text: isActivating ? "Loading..." : "Set Active"
                                        visible: dlState === "downloaded" && !isActive
                                        enabled: !busyActivating
                                        onClicked: settingsModalVM.activateAsrModel(modelData.key)
                                    }

                                    Button {
                                        text: "Unload"
                                        visible: isActive
                                        enabled: !busyActivating
                                        onClicked: settingsModalVM.unloadAsrModel()
                                    }

                                    Button {
                                        text: "Delete"
                                        visible: dlState === "downloaded" && !isActive
                                        enabled: !busyActivating
                                        onClicked: settingsModalVM.deleteAsrModel(modelData.key)
                                    }

                                    Item { Layout.fillWidth: true }
                                }
                            }
                        }
                    }

                    Item { Layout.fillHeight: true }
                }
            }

            // ── Transcription section ──
            ColumnLayout {
                spacing: 16

                Label {
                    text: "Transcription"
                    font.pixelSize: 18
                    font.bold: true
                    color: palette.text
                }

                // ── Input device selection ──
                Label {
                    text: "Input Device"
                    font.bold: true
                    color: palette.text
                }

                ComboBox {
                    id: inputDeviceCombo
                    Layout.fillWidth: true
                    model: settingsModalVM ? settingsModalVM.inputDeviceNames : ["System Default"]
                    currentIndex: settingsModalVM ? settingsModalVM.selectedInputDeviceIndex : 0
                    onActivated: function(index) {
                        if (settingsModalVM) settingsModalVM.setInputDevice(index)
                    }
                }

                // ── File transcription drop zone ──
                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: dropContent.implicitHeight + 24
                    radius: 6
                    color: dropArea.containsDrag ? Qt.darker(palette.alternateBase, 1.1) : palette.alternateBase
                    border.color: dropArea.containsDrag ? palette.highlight : palette.mid
                    border.width: dropArea.containsDrag ? 2 : 1
                    border.pixelAligned: true

                    DropArea {
                        id: dropArea
                        anchors.fill: parent
                        keys: ["text/uri-list"]
                        onDropped: function(drop) {
                            if (drop.hasUrls && drop.urls.length > 0) {
                                settingsModalVM.transcribeFile(drop.urls[0].toString())
                            }
                        }
                    }

                    RowLayout {
                        id: dropContent
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 12

                        Label {
                            text: "Drop an audio file here to transcribe (result copied to clipboard)"
                            wrapMode: Text.WordWrap
                            Layout.fillWidth: true
                            color: palette.text
                        }

                        Button {
                            text: "Upload File"
                            enabled: settingsModalVM ? !settingsModalVM.sampleFileInProgress : true
                            onClicked: fileDialog.open()
                        }
                    }
                }

                // ── Saved recordings retention ──
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 12

                    Label {
                        text: "Saved Recordings"
                        font.bold: true
                        color: palette.text
                    }

                    SpinBox {
                        id: maxSavedRecordingsSpin
                        from: 0
                        to: 10000
                        editable: true
                        value: settingsModalVM ? settingsModalVM.maxSavedRecordings : 100
                        onValueModified: {
                            if (settingsModalVM) settingsModalVM.setMaxSavedRecordings(value)
                        }
                    }

                    Label {
                        text: "per source (0 = unlimited)"
                        color: palette.placeholderText
                        Layout.fillWidth: true
                    }
                }

                RowLayout {
                    spacing: 12

                    Button {
                        text: "Open Recordings Folder"
                        onClicked: settingsModalVM.openRecordingsFolder()
                    }

                    ProgressBar {
                        Layout.fillWidth: true
                        visible: settingsModalVM ? settingsModalVM.sampleFileInProgress : false
                        value: settingsModalVM ? settingsModalVM.sampleFileProgress : 0
                        from: 0.0
                        to: 1.0
                    }

                    Label {
                        visible: settingsModalVM ? settingsModalVM.sampleFileInProgress : false
                        text: settingsModalVM ? Math.round(settingsModalVM.sampleFileProgress * 100) + "%" : ""
                        color: palette.text
                    }
                }

                Item { Layout.fillHeight: true }
            }

            // ── Phone section ──
            // Scrolls, because the pairing QR code is taller than the modal on small screens.
            ScrollView {
                id: phoneScroll
                contentWidth: availableWidth

                ColumnLayout {
                    id: phoneSection
                    width: phoneScroll.availableWidth
                    spacing: 16

                    function saveAccount() {
                        settingsModalVM.setPhoneAccount(phoneService.text, phoneAccount.text, phonePassword.text)
                    }

                    Label {
                        text: "Phone"
                        font.pixelSize: 18
                        font.bold: true
                        color: palette.text
                    }

                    Label {
                        text: "XMPP account for calls from the phone app. Changes apply the next time listening starts."
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                        color: palette.text
                    }

                    GridLayout {
                        columns: 2
                        columnSpacing: 12
                        Layout.fillWidth: true

                        Label { text: "WebSocket URL"; color: palette.text }
                        TextField {
                            id: phoneService
                            Layout.fillWidth: true
                            placeholderText: "wss://example.org/xmpp-websocket"
                            text: settingsModalVM.phoneAccount.service ?? ""
                            onEditingFinished: phoneSection.saveAccount()
                        }

                        Label { text: "Account"; color: palette.text }
                        TextField {
                            id: phoneAccount
                            Layout.fillWidth: true
                            placeholderText: "user@example.org"
                            text: settingsModalVM.phoneAccount.account ?? ""
                            onEditingFinished: phoneSection.saveAccount()
                        }

                        Label { text: "Password"; color: palette.text }
                        TextField {
                            id: phonePassword
                            Layout.fillWidth: true
                            echoMode: TextInput.Password
                            text: settingsModalVM.phoneAccount.password ?? ""
                            onEditingFinished: phoneSection.saveAccount()
                        }
                    }

                    CheckBox {
                        id: autoListenCheck
                        text: "Auto-listen for calls on startup"
                        checked: !!settingsModalVM.phoneAccount.auto_listen
                        onToggled: settingsModalVM.setPhoneAutoListen(checked)
                    }

                    Label {
                        readonly property var device: settingsModalVM.phoneAccount.device
                        text: (device ? "Paired phone: " + device.name
                                        + ", paired on " + new Date(device.pairedAt).toLocaleString()
                                        + (device.lastSeen ? ", last seen " + new Date(device.lastSeen).toLocaleString() : "")
                                        + "."
                                      : "No phone is paired.")
                              + " Pairing a phone replaces the paired phone."
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                        color: palette.text
                    }

                    RowLayout {
                        spacing: 8

                        Button {
                            text: phoneVS.pairing ? "Cancel pairing" : "Pair a phone"
                            onClicked: phoneVS.pairing ? settingsModalVM.cancelPhonePairing()
                                                       : settingsModalVM.startPhonePairing()
                        }

                        // Also changes the XMPP password, because the removed phone knows it.
                        Button {
                            text: "Remove"
                            visible: !!settingsModalVM.phoneAccount.device
                            onClicked: settingsModalVM.removePhone()
                        }
                    }

                    Image {
                        visible: source != ""
                        source: settingsModalVM.pairingQr
                        smooth: false
                    }

                    // The phone app reads this text once to pair.
                    TextArea {
                        id: pairingText
                        visible: phoneVS.pairing_text !== ""
                        Layout.fillWidth: true
                        readOnly: true
                        wrapMode: TextEdit.WrapAnywhere
                        text: phoneVS.pairing_text
                    }

                    Button {
                        text: "Copy pairing text"
                        visible: pairingText.visible
                        onClicked: {
                            pairingText.selectAll()
                            pairingText.copy()
                        }
                    }

                    Label {
                        text: "Push notifications (FCM)"
                        font.pixelSize: 15
                        font.bold: true
                        color: palette.text
                    }

                    GridLayout {
                        columns: 2
                        columnSpacing: 12
                        Layout.fillWidth: true

                        Label { text: "Service account JSON"; color: palette.text }
                        TextField {
                            id: fcmServiceAccount
                            Layout.fillWidth: true
                            placeholderText: "~/.config/vii/fcm-service-account.json"
                            text: settingsModalVM.phoneAccount.fcm_service_account ?? ""
                            onEditingFinished: settingsModalVM.setFcmServiceAccount(text)
                        }
                    }

                    Label {
                        text: settingsModalVM.phoneAccount.fcm_token
                              ? "Phone push token registered."
                              : "Phone push token not registered yet (connect the phone app after enabling Push)."
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                        color: palette.text
                    }

                    RowLayout {
                        spacing: 8

                        Button {
                            text: "Test alert"
                            enabled: !!settingsModalVM.phoneAccount.fcm_token
                            onClicked: settingsModalVM.sendTestPush("alert")
                        }

                        Button {
                            text: "Test call"
                            enabled: !!settingsModalVM.phoneAccount.fcm_token
                            onClicked: settingsModalVM.sendTestPush("call")
                        }
                    }

                    Label {
                        visible: settingsModalVM.pushTestStatus !== ""
                        text: settingsModalVM.pushTestStatus
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                        color: palette.text
                    }
                }
            }
        }
    }

    FileDialog {
        id: fileDialog
        title: "Select audio file"
        nameFilters: ["Audio files (*.wav *.flac *.mp3 *.ogg *.m4a)", "All files (*)"]
        onAccepted: settingsModalVM.transcribeFile(selectedFile.toString())
    }
}
