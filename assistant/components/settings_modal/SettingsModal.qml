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
                }

                Item { Layout.fillHeight: true }
            }

            // ── Models section ──
            ColumnLayout {
                spacing: 16

                Label {
                    text: "Models"
                    font.pixelSize: 18
                    font.bold: true
                    color: palette.text
                }

                Label {
                    text: "Select and load the active inference model on the configured server."
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                    color: palette.text
                }

                Label {
                    property bool connected: inferenceStatusVS ? inferenceStatusVS.connected : false
                    text: connected
                          ? "Server " + appVM.serverHost + " Connected"
                          : "Server " + appVM.serverHost + " Disconnected"
                    color: connected ? "#4CAF50" : "#f44336"
                    font.bold: true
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

                        function syncSelectedModel() {
                            if (!settingsState) return
                            for (let j = 0; j < settingsModelList.count; j++) {
                                if (settingsModelList.get(j).key === settingsState.selected_model) {
                                    settingsModelCombo.currentIndex = j
                                    return
                                }
                            }
                        }

                        Component.onCompleted: {
                            let models = appVM.getAvailableModels()
                            settingsModelList.clear()
                            for (let i = 0; i < models.length; i++) {
                                settingsModelList.append(models[i])
                            }
                            syncSelectedModel()
                        }

                        Connections {
                            target: settingsState
                            function onSelected_model_changed() {
                                settingsModelCombo.syncSelectedModel()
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

                Item { Layout.fillHeight: true }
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
                                var path = drop.urls[0].toString()
                                if (path.startsWith("file://")) path = path.substring(7)
                                settingsModalVM.transcribeFile(path)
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
                    text: "Base URL for the VII inference server (used by VII and companion tools)."
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                    color: palette.text
                }

                GridLayout {
                    columns: 2
                    columnSpacing: 12
                    Layout.fillWidth: true

                    Label { text: "Inference Server URL"; color: palette.text }
                    TextField {
                        id: inferenceServerUrlField
                        Layout.fillWidth: true
                        placeholderText: "http://localhost:8008"
                        text: settingsModalVM ? settingsModalVM.inferenceServerUrl : ""
                        onEditingFinished: {
                            if (settingsModalVM) settingsModalVM.setInferenceServerUrl(text)
                        }
                    }
                }

                Item { Layout.fillHeight: true }
            }
        }
    }

    FileDialog {
        id: fileDialog
        title: "Select audio file"
        nameFilters: ["Audio files (*.wav *.flac *.mp3 *.ogg *.m4a)", "All files (*)"]
        onAccepted: {
            var path = selectedFile.toString()
            if (path.startsWith("file://")) {
                path = path.substring(7)
            }
            settingsModalVM.transcribeFile(path)
        }
    }
}
