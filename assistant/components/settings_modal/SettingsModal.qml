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
            Layout.preferredWidth: 150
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
                model: ["General", "Models", "Transcription", "Phone", "Server"]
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

            // ── Models section ──
            ScrollView {
                id: modelsScroll
                contentWidth: availableWidth

                ColumnLayout {
                    width: modelsScroll.availableWidth
                    spacing: 16

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10

                        Label {
                            text: "Models"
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

                    Label {
                        property bool connected: inferenceStatusVS ? inferenceStatusVS.connected : false
                        text: connected
                              ? "Server " + appVM.serverHost + " Connected"
                              : "Server " + appVM.serverHost + " Disconnected"
                        color: connected ? "#4CAF50" : "#f44336"
                        font.bold: true
                    }

                    // ── General VLM / Chat ──
                    Label {
                        text: "General VLM / Chat"
                        font.pixelSize: 15
                        font.bold: true
                        color: palette.text
                    }

                    Label {
                        text: {
                            if (!inferenceStatusVS) return "Model: unknown"
                            let state = inferenceStatusVS.model_state
                            let key = inferenceStatusVS.model_key
                            if (state === "loaded" && key) return "Model: " + key
                            if (state === "loading") return "Model: loading..."
                            if (state === "unloaded") return "Model: unloaded"
                            return "Model: unknown"
                        }
                        color: {
                            if (!inferenceStatusVS) return "#888"
                            let state = inferenceStatusVS.model_state
                            if (state === "loaded") return "#4CAF50"
                            if (state === "loading") return "#FFA726"
                            return "#888"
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

                    // ── Local VLM Runtime (llama-server) ──
                    Rectangle {
                        id: llamaRuntimeCard
                        readonly property var rt: settingsModalVM && settingsModalVM.llamaRuntime ? settingsModalVM.llamaRuntime : ({})
                        readonly property bool hasData: !!rt.name
                        readonly property bool downloadable: !!rt.downloadable
                        readonly property string rtState: rt.state || "not_installed"
                        readonly property bool installed: rtState === "installed"
                        readonly property string rtError: (settingsModalVM ? settingsModalVM.llamaRuntimeErrorMessage : "") || rt.error_message || ""

                        Layout.fillWidth: true
                        implicitHeight: llamaRtCol.implicitHeight + 20
                        radius: 6
                        color: palette.alternateBase
                        border.color: installed ? "#4CAF50" : palette.mid
                        border.width: 1

                        ColumnLayout {
                            id: llamaRtCol
                            anchors.fill: parent
                            anchors.margins: 10
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8

                                Label {
                                    text: llamaRuntimeCard.downloadable
                                          ? "VLM Runtime (llama-server · Vulkan)"
                                          : "VLM Runtime (llama-server)"
                                    font.bold: true
                                    color: palette.text
                                    Layout.fillWidth: true
                                    elide: Text.ElideRight
                                }

                                Label {
                                    text: {
                                        if (!llamaRuntimeCard.hasData) return "Unavailable"
                                        if (llamaRuntimeCard.rtState === "downloading") {
                                            let pct = Math.round((llamaRuntimeCard.rt.download_progress || 0) * 100)
                                            return "Downloading " + pct + "%"
                                        }
                                        if (llamaRuntimeCard.installed) {
                                            let ver = llamaRuntimeCard.rt.installed_version || llamaRuntimeCard.rt.version || ""
                                            if (llamaRuntimeCard.rt.source === "managed")
                                                return ver ? ("Installed · " + ver) : "Installed"
                                            return "System package"
                                        }
                                        if (llamaRuntimeCard.rtState === "error") return "Error"
                                        return llamaRuntimeCard.downloadable ? "Not installed" : "Not found on PATH"
                                    }
                                    font.pixelSize: 12
                                    font.bold: llamaRuntimeCard.installed || llamaRuntimeCard.rtState === "downloading"
                                    color: {
                                        if (llamaRuntimeCard.rtState === "downloading") return "#FFA726"
                                        if (llamaRuntimeCard.installed) return "#4CAF50"
                                        if (llamaRuntimeCard.rtState === "error") return "#f44336"
                                        return palette.text
                                    }
                                }
                            }

                            Label {
                                visible: !llamaRuntimeCard.hasData
                                text: "Connect to an inference server to inspect llama-server runtime availability."
                                font.pixelSize: 11
                                color: palette.text
                                opacity: 0.7
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }

                            // Windows downloadable details
                            Label {
                                visible: llamaRuntimeCard.hasData && llamaRuntimeCard.downloadable
                                text: {
                                    let ver = llamaRuntimeCard.rt.installed_version || llamaRuntimeCard.rt.version || ""
                                    let sz = llamaRuntimeCard.rt.approx_size_mb || 0
                                    if (llamaRuntimeCard.installed && llamaRuntimeCard.rt.executable_path)
                                        return "Vulkan GPU runtime (" + ver + ") · " + llamaRuntimeCard.rt.executable_path
                                    return "Official llama.cpp Vulkan build (" + ver + ", ~" + sz + " MB). Required to run local GGUF VLMs."
                                }
                                font.pixelSize: 11
                                color: palette.text
                                opacity: 0.75
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }

                            // Linux / non-downloadable informational label
                            Label {
                                visible: llamaRuntimeCard.hasData && !llamaRuntimeCard.downloadable
                                text: llamaRuntimeCard.installed
                                      ? ("Using system binary: " + (llamaRuntimeCard.rt.executable_path || "llama-server"))
                                      : (llamaRuntimeCard.rt.install_hint || "Install llama.cpp / llama-server via your system package manager so 'llama-server' is on PATH.")
                                font.pixelSize: 11
                                color: palette.text
                                opacity: 0.75
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }

                            ColumnLayout {
                                visible: llamaRuntimeCard.rtState === "downloading"
                                Layout.fillWidth: true
                                spacing: 4

                                ProgressBar {
                                    Layout.fillWidth: true
                                    from: 0.0
                                    to: 1.0
                                    value: llamaRuntimeCard.rt.download_progress || 0.0
                                    indeterminate: (llamaRuntimeCard.rt.total_bytes || 0) <= 0
                                }

                                Label {
                                    text: {
                                        let dlMb = ((llamaRuntimeCard.rt.downloaded_bytes || 0) / 1048576).toFixed(1)
                                        let totMb = ((llamaRuntimeCard.rt.total_bytes || 0) / 1048576).toFixed(1)
                                        if ((llamaRuntimeCard.rt.total_bytes || 0) > 0)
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
                                visible: llamaRuntimeCard.rtError !== ""
                                text: llamaRuntimeCard.rtError
                                font.pixelSize: 11
                                color: "#f44336"
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }

                            RowLayout {
                                visible: llamaRuntimeCard.hasData && llamaRuntimeCard.downloadable
                                Layout.fillWidth: true
                                spacing: 8

                                Button {
                                    text: llamaRuntimeCard.rtState === "error" ? "Retry Download" : "Download Vulkan Runtime"
                                    visible: !llamaRuntimeCard.installed && llamaRuntimeCard.rtState !== "downloading"
                                    onClicked: settingsModalVM.downloadLlamaRuntime()
                                }

                                Button {
                                    text: "Cancel"
                                    visible: llamaRuntimeCard.rtState === "downloading"
                                    onClicked: settingsModalVM.cancelLlamaRuntimeDownload()
                                }

                                Button {
                                    text: "Delete"
                                    visible: llamaRuntimeCard.installed && llamaRuntimeCard.rt.source === "managed" && llamaRuntimeCard.rtState !== "downloading"
                                    onClicked: settingsModalVM.deleteLlamaRuntime()
                                }

                                Item { Layout.fillWidth: true }
                            }
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        height: 1
                        color: palette.mid
                        opacity: 0.6
                    }

                    // ── Speech-to-Text (ASR) ──
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8

                        Label {
                            text: "Speech-to-Text (ASR)"
                            font.pixelSize: 15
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
                        text: "Download models onto the inference server first, then set one active for desktop dictation, phone calls, and file transcription."
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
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
                            radius: 6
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
                            placeholderText: "~/.config/vii-assistant/fcm-service-account.json"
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

            // ── Server section ──
            ColumnLayout {
                spacing: 16

                Label {
                    text: "Server"
                    font.pixelSize: 18
                    font.bold: true
                    color: palette.text
                }

                Label {
                    text: "Leave the remote URL empty to automatically run the built-in local inference server. Set a remote address (e.g. WSL or another machine) to connect externally instead."
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                    color: palette.text
                }

                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: serverModeCol.implicitHeight + 16
                    radius: 6
                    color: palette.alternateBase
                    border.color: palette.mid
                    border.width: 1

                    ColumnLayout {
                        id: serverModeCol
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 4

                        Label {
                            property bool isLocal: settingsModalVM ? settingsModalVM.usingLocalServer : true
                            text: isLocal
                                  ? "Mode: Built-in local server"
                                  : "Mode: Remote inference server"
                            font.bold: true
                            color: palette.text
                        }

                        Label {
                            property bool connected: inferenceStatusVS ? inferenceStatusVS.connected : false
                            text: (connected ? "Connected · " : "Disconnected · ")
                                  + (settingsModalVM ? settingsModalVM.activeServerUrl : "")
                            font.pixelSize: 12
                            color: connected ? "#4CAF50" : "#f44336"
                            wrapMode: Text.WordWrap
                            Layout.fillWidth: true
                        }
                    }
                }

                GridLayout {
                    columns: 2
                    columnSpacing: 12
                    Layout.fillWidth: true

                    Label { text: "Remote Server URL"; color: palette.text }
                    TextField {
                        id: inferenceServerUrlField
                        Layout.fillWidth: true
                        placeholderText: "Empty = built-in local server (or e.g. http://localhost:8008)"
                        text: settingsModalVM ? settingsModalVM.inferenceServerUrl : ""
                        onAccepted: {
                            if (settingsModalVM) settingsModalVM.setInferenceServerUrl(text)
                        }
                    }
                }

                RowLayout {
                    spacing: 10

                    Button {
                        text: "Apply"
                        onClicked: {
                            if (settingsModalVM) settingsModalVM.setInferenceServerUrl(inferenceServerUrlField.text)
                        }
                    }

                    Button {
                        text: "Use Built-in Local"
                        enabled: settingsModalVM ? !settingsModalVM.usingLocalServer : false
                        onClicked: {
                            inferenceServerUrlField.text = ""
                            if (settingsModalVM) settingsModalVM.setInferenceServerUrl("")
                        }
                    }

                    Item { Layout.fillWidth: true }
                }

                Item { Layout.fillHeight: true }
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
