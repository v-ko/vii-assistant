import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Debug window popup: status/info log, connection summary, and Screen Debug launcher.
Popup {
    id: debugPopup
    modal: true
    focus: true
    anchors.centerIn: parent
    width: Math.min(parent ? parent.width * 0.6 : 560, 600)
    height: Math.min(parent ? parent.height * 0.75 : 420, 440)
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

    background: Rectangle {
        color: palette.window
        border.color: palette.mid
        border.width: 1
        radius: 8
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 18
        spacing: 12

        RowLayout {
            Layout.fillWidth: true

            Label {
                text: "Debug"
                font.pixelSize: 17
                font.bold: true
                color: palette.text
                Layout.fillWidth: true
            }

            Button {
                text: "Screen Debug"
                onClicked: appVM.showScreenDebug()
                ToolTip.text: "Show screen layout debug window"
                ToolTip.visible: hovered
            }
        }

        // Connection & status summary
        RowLayout {
            Layout.fillWidth: true
            spacing: 16

            Label {
                property bool connected: inferenceStatusVS ? inferenceStatusVS.connected : false
                text: connected
                      ? "Server " + appVM.serverHost + " Connected"
                      : "Server " + appVM.serverHost + " Disconnected"
                color: connected ? "#4CAF50" : "#f44336"
                font.pixelSize: 12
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
                font.pixelSize: 12
            }

            Label {
                text: "Phone: " + (phoneVS ? phoneVS.status : "idle")
                color: palette.text
                font.pixelSize: 12
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
        }

        Label {
            text: "Status log"
            font.bold: true
            font.pixelSize: 12
            color: palette.text
        }

        ScrollView {
            Layout.fillWidth: true
            Layout.fillHeight: true

            TextArea {
                readOnly: true
                placeholderText: "No status messages yet."
                wrapMode: TextArea.Wrap
                text: settingsState ? settingsState.info_messages : ""
                color: palette.text
                font.family: "monospace"
                font.pixelSize: 12

                background: Rectangle {
                    color: palette.base
                    border.color: palette.mid
                    border.width: 1
                    radius: 4
                }
            }
        }
    }
}
