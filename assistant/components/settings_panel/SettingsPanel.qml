import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Slim vertical action rail sitting between the chat interface (left) and Agent Vision (right).
Rectangle {
    id: railRoot
    color: palette.base
    radius: 4
    border.color: palette.mid
    border.width: 1

    signal openShareScreen()
    signal openDebug()

    property int buttonHeight: 32

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 8
        spacing: 8

        Button {
            id: expandTerminalBtn
            objectName: "expandTerminalBtn"
            text: terminalState && terminalState.expanded ? "\u2921 Compact" : "\u2922 Maximize"
            highlighted: terminalState ? terminalState.expanded : false
            Layout.fillWidth: true
            Layout.preferredHeight: buttonHeight
            onClicked: if (terminalState) terminalState.toggleExpanded()
            ToolTip.text: terminalState && terminalState.expanded
                          ? "Restore compact half-screen drop-down (Ctrl+Shift+M)"
                          : "Expand terminal to maximized screen size (Ctrl+Shift+M)"
            ToolTip.visible: hovered
        }

        Button {
            id: shareScreenBtn
            text: appVM && appVM.screenShareActive ? "\u25CF Share screen" : "Share screen"
            highlighted: appVM ? appVM.screenShareActive : false
            Layout.fillWidth: true
            Layout.preferredHeight: buttonHeight
            onClicked: railRoot.openShareScreen()
            ToolTip.text: appVM && appVM.screenShareActive
                          ? "Live MCP screen sharing is active — click to manage or revoke"
                          : "Attach a screenshot to chat or grant live MCP screen access"
            ToolTip.visible: hovered
        }

        Button {
            text: "OCR clipboard"
            Layout.fillWidth: true
            Layout.preferredHeight: buttonHeight
            enabled: settingsState ? !settingsState.assistant_working : true
            onClicked: appVM.ocrClipboard()
            ToolTip.text: "Run OCR on clipboard image"
            ToolTip.visible: hovered
        }

        Button {
            text: phoneVS && phoneVS.listening ? "Phone: On" : "Phone: Off"
            highlighted: phoneVS ? phoneVS.listening : false
            Layout.fillWidth: true
            Layout.preferredHeight: buttonHeight
            onClicked: appVM.togglePhoneListening()
            ToolTip.text: "Phone: " + (phoneVS ? phoneVS.status : "idle")
            ToolTip.visible: hovered
        }

        Item { Layout.fillHeight: true }

        // Compact inference server & model status indicators
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4

            Item {
                id: infStatusItem
                Layout.fillWidth: true
                implicitHeight: 18

                property bool connected: inferenceStatusVS ? inferenceStatusVS.connected : false

                RowLayout {
                    anchors.fill: parent
                    spacing: 6

                    Rectangle {
                        width: 8
                        height: 8
                        radius: 4
                        color: infStatusItem.connected ? "#4CAF50" : "#f44336"
                        Layout.alignment: Qt.AlignVCenter
                    }

                    Label {
                        text: "INF " + (appVM ? appVM.serverHost : "")
                        font.pixelSize: 11
                        color: infStatusItem.connected ? palette.text : "#f44336"
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                        Layout.alignment: Qt.AlignVCenter
                    }
                }

                HoverHandler { id: infHover }
                ToolTip.visible: infHover.hovered
                ToolTip.text: "Inference server (" + (appVM ? appVM.serverHost : "") + "): "
                              + (infStatusItem.connected ? "Connected" : "Disconnected")
            }

            Item {
                id: modelStatusItem
                Layout.fillWidth: true
                implicitHeight: 18

                property string state: inferenceStatusVS ? inferenceStatusVS.model_state : "unknown"
                property string key: inferenceStatusVS ? inferenceStatusVS.model_key : ""

                RowLayout {
                    anchors.fill: parent
                    spacing: 6

                    Rectangle {
                        width: 8
                        height: 8
                        radius: 4
                        color: {
                            if (modelStatusItem.state === "loaded") return "#4CAF50"
                            if (modelStatusItem.state === "loading") return "#FFA726"
                            return "#888"
                        }
                        Layout.alignment: Qt.AlignVCenter
                    }

                    Label {
                        text: {
                            if (modelStatusItem.state === "loaded" && modelStatusItem.key)
                                return modelStatusItem.key
                            if (modelStatusItem.state === "loading")
                                return "loading…"
                            if (modelStatusItem.state === "unloaded")
                                return "unloaded"
                            return "no model"
                        }
                        font.pixelSize: 11
                        color: palette.text
                        opacity: modelStatusItem.state === "loaded" ? 0.9 : 0.65
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                        Layout.alignment: Qt.AlignVCenter
                    }
                }

                HoverHandler { id: modelHover }
                ToolTip.visible: modelHover.hovered
                ToolTip.text: "Model (" + modelStatusItem.state + ")"
                              + (modelStatusItem.key ? ": " + modelStatusItem.key : "")
            }

            Button {
                id: updateActionBtn
                objectName: "updateActionBtn"
                visible: updateStatusVS ? updateStatusVS.has_action : false
                enabled: updateStatusVS ? (updateStatusVS.can_apply && !updateStatusVS.updating) : false
                highlighted: updateStatusVS ? (updateStatusVS.state === "update_available" || updateStatusVS.state === "restart_required") : false
                Layout.fillWidth: true
                Layout.preferredHeight: 28
                Layout.topMargin: 4
                text: {
                    if (!updateStatusVS) return ""
                    if (updateStatusVS.updating) return "Updating\u2026"
                    if (updateStatusVS.state === "dirty") return "Update (dirty)"
                    if (updateStatusVS.behind > 1) return "\u2191 Update (" + updateStatusVS.behind + ")"
                    return "\u2191 Update"
                }
                onClicked: appVM.applyUpdate()
                ToolTip.visible: hovered
                ToolTip.text: {
                    if (!updateStatusVS) return ""
                    var tip = updateStatusVS.message || updateStatusVS.state
                    if (updateStatusVS.running_short_commit && updateStatusVS.latest_short_commit
                            && updateStatusVS.running_short_commit !== updateStatusVS.latest_short_commit) {
                        tip += " (" + updateStatusVS.running_short_commit + " \u2192 " + updateStatusVS.latest_short_commit + ")"
                    }
                    if (updateStatusVS.commit_summary) {
                        tip += "\n" + updateStatusVS.commit_summary
                    }
                    return tip
                }
            }
        }

        Button {
            text: "Debug"
            Layout.fillWidth: true
            Layout.preferredHeight: buttonHeight
            onClicked: railRoot.openDebug()
            ToolTip.text: "Status log, connection info, and Screen Debug"
            ToolTip.visible: hovered
        }

        Button {
            text: "\u2699 Settings"
            Layout.fillWidth: true
            Layout.preferredHeight: buttonHeight
            onClicked: settingsModalVM.show()
            ToolTip.text: "Open settings"
            ToolTip.visible: hovered
        }

        Button {
            text: "Quit"
            Layout.fillWidth: true
            Layout.preferredHeight: buttonHeight
            onClicked: Qt.quit()
            ToolTip.text: "Quit Vii"
            ToolTip.visible: hovered
        }
    }
}
