import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Share Screen menu: pick a screen, attach a one-shot screenshot to chat,
// or enable/rotate/revoke live MCP screen access via an access code.
Popup {
    id: sharePopup
    modal: true
    focus: true
    anchors.centerIn: parent
    width: Math.min(parent ? parent.width * 0.55 : 460, 480)
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

    onOpened: populateScreens()

    background: Rectangle {
        color: palette.window
        border.color: palette.mid
        border.width: 1
        radius: 8
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 18
        spacing: 14

        Label {
            text: "Share Screen"
            font.pixelSize: 17
            font.bold: true
            color: palette.text
        }

        // ── Screen selector ──
        RowLayout {
            Layout.fillWidth: true
            spacing: 8

            Label {
                text: "Screen:"
                color: palette.text
                Layout.alignment: Qt.AlignVCenter
            }

            ComboBox {
                id: shareScreenCombo
                Layout.fillWidth: true
                model: ListModel { id: shareScreenModel }
                textRole: "displayName"
                valueRole: "name"

                onActivated: function(index) {
                    let item = shareScreenModel.get(index)
                    if (item) appVM.setScreen(item.name)
                }

                Connections {
                    target: appVM
                    function onScreen_list_changed() {
                        sharePopup.populateScreens()
                    }
                }

                Connections {
                    target: settingsState
                    function onCapture_screen_changed() {
                        sharePopup.selectCurrentScreen()
                    }
                }
            }
        }

        // ── One-shot screenshot attachment ──
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: oneShotCol.implicitHeight + 20
            radius: 6
            color: palette.alternateBase
            border.color: palette.mid
            border.width: 1

            ColumnLayout {
                id: oneShotCol
                anchors.fill: parent
                anchors.margins: 10
                spacing: 8

                Label {
                    text: "One-shot screenshot"
                    font.bold: true
                    color: palette.text
                }

                Label {
                    text: "Capture the selected screen once and stage it in the active desktop chat."
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                    color: palette.text
                    opacity: 0.8
                    font.pixelSize: 12
                }

                Button {
                    text: "Attach screenshot to chat"
                    Layout.fillWidth: true
                    onClicked: {
                        let screenName = sharePopup.selectedScreenName()
                        appVM.attachScreenToChat(screenName)
                        sharePopup.close()
                    }
                }
            }
        }

        // ── Live MCP access code ──
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: mcpCol.implicitHeight + 20
            radius: 6
            color: palette.alternateBase
            border.color: appVM && appVM.screenShareActive ? "#4CAF50" : palette.mid
            border.width: 1

            ColumnLayout {
                id: mcpCol
                anchors.fill: parent
                anchors.margins: 10
                spacing: 8

                RowLayout {
                    Layout.fillWidth: true

                    Label {
                        text: "Live MCP access (vii_get_screenshot)"
                        font.bold: true
                        color: palette.text
                        Layout.fillWidth: true
                    }

                    Label {
                        text: appVM && appVM.screenShareActive ? "ACTIVE" : "OFF"
                        font.bold: true
                        font.pixelSize: 11
                        color: appVM && appVM.screenShareActive ? "#4CAF50" : "#888"
                    }
                }

                Label {
                    text: appVM && appVM.screenShareActive
                          ? "Give an agent this access code so it can capture the shared screen. Rotate or revoke to cut off access immediately."
                          : "Grant temporary screen access to any MCP-connected agent via a revocable access code."
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                    color: palette.text
                    opacity: 0.8
                    font.pixelSize: 12
                }

                Button {
                    visible: !(appVM && appVM.screenShareActive)
                    text: "Enable live screen access"
                    Layout.fillWidth: true
                    onClicked: appVM.startScreenShare(sharePopup.selectedScreenName())
                }

                TextField {
                    visible: appVM ? appVM.screenShareActive : false
                    Layout.fillWidth: true
                    readOnly: true
                    selectByMouse: true
                    text: appVM ? appVM.screenShareCode : ""
                    font.family: "monospace"
                }

                RowLayout {
                    visible: appVM ? appVM.screenShareActive : false
                    Layout.fillWidth: true
                    spacing: 6

                    Button {
                        text: "Copy code"
                        Layout.fillWidth: true
                        onClicked: appVM.copyToClipboard(appVM.screenShareCode)
                    }

                    Button {
                        text: "Copy prompt"
                        Layout.fillWidth: true
                        onClicked: appVM.copyToClipboard(appVM.screenSharePromptSnippet)
                    }
                }

                RowLayout {
                    visible: appVM ? appVM.screenShareActive : false
                    Layout.fillWidth: true
                    spacing: 6

                    Button {
                        text: "Rotate key"
                        Layout.fillWidth: true
                        onClicked: appVM.rotateScreenShareCode()
                    }

                    Button {
                        text: "Revoke"
                        Layout.fillWidth: true
                        onClicked: appVM.revokeScreenShare()
                    }
                }
            }
        }

        Label {
            visible: appVM && appVM.screenShareStatus !== ""
            text: appVM ? appVM.screenShareStatus : ""
            wrapMode: Text.WordWrap
            Layout.fillWidth: true
            font.pixelSize: 12
            color: palette.text
            opacity: 0.85
        }
    }

    function selectedScreenName() {
        let item = shareScreenModel.get(shareScreenCombo.currentIndex)
        if (item) return item.name
        return settingsState ? settingsState.capture_screen : ""
    }

    function populateScreens() {
        shareScreenModel.clear()
        let screens = appVM.getScreenList()
        for (let i = 0; i < screens.length; i++) {
            shareScreenModel.append(screens[i])
        }
        selectCurrentScreen()
    }

    function selectCurrentScreen() {
        if (!settingsState) return
        for (let j = 0; j < shareScreenModel.count; j++) {
            if (shareScreenModel.get(j).name === settingsState.capture_screen) {
                shareScreenCombo.currentIndex = j
                return
            }
        }
    }
}
