import QtQuick

Window {
    id: overlayWindow

    // Set by the loader to position on the correct screen
    property int screenX: 0
    property int screenY: 0
    property int screenWidth: 0
    property int screenHeight: 0

    width: overlayContent.width + 32
    height: overlayContent.height + 16
    x: screenX + (screenWidth - width) / 2
    y: screenY + screenHeight * 0.03
    visible: recordingOverlayVM ? recordingOverlayVM.has_view_state : false
    color: "transparent"
    flags: Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
           | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus
           | Qt.X11BypassWindowManagerHint

    Rectangle {
        id: overlayContent
        anchors.centerIn: parent
        width: contentLoader.width + 24
        height: 40
        radius: 20
        color: "#881a1a2e"

        Loader {
            id: contentLoader
            anchors.centerIn: parent
            sourceComponent: {
                var mode = recordingOverlayVM ? recordingOverlayVM.ui_mode : ""
                if (mode === "recording" || mode === "arming" || mode === "call")
                    return barsComponent
                if (mode === "transcribing")
                    return transcribingComponent
                return null
            }
        }
    }

    Component {
        id: barsComponent
        Row {
            id: bars
            spacing: 3
            readonly property bool inCall: recordingOverlayVM.ui_mode === "call"
            readonly property bool arming: recordingOverlayVM.ui_mode === "arming"

            // Phone badge when transcribing from the phone audio channel
            Text {
                visible: bars.inCall
                text: "\uD83D\uDCDE"
                font.pixelSize: 14
                anchors.verticalCenter: parent.verticalCenter
            }

            Item {
                width: 6
                height: 1
                visible: bars.inCall
            }

            Repeater {
                model: 10
                Rectangle {
                    id: bar
                    width: 5
                    radius: 2.5
                    property real armingScale: 0.55
                    height: bars.arming
                        ? 8 * armingScale
                        : Math.max(4, recordingOverlayVM.bar_levels[index] * 28)
                    opacity: bars.arming ? (0.35 + 0.35 * (armingScale - 0.55)) : 1.0
                    anchors.verticalCenter: parent.verticalCenter
                    color: bars.arming ? "#9ca3af" : (bars.inCall ? "#ff4d5e" : "#44ff88")

                    Behavior on color {
                        ColorAnimation { duration: 150 }
                    }
                    Behavior on height {
                        enabled: !bars.arming
                        NumberAnimation { duration: 80; easing.type: Easing.OutQuad }
                    }

                    SequentialAnimation on armingScale {
                        running: bars.arming
                        loops: Animation.Infinite
                        PauseAnimation {
                            duration: Math.min(index, 9 - index) * 70
                        }
                        NumberAnimation {
                            from: 0.55
                            to: 1.5
                            duration: 420
                            easing.type: Easing.InOutSine
                        }
                        NumberAnimation {
                            from: 1.5
                            to: 0.55
                            duration: 420
                            easing.type: Easing.InOutSine
                        }
                        PauseAnimation {
                            duration: (4 - Math.min(index, 9 - index)) * 70
                        }
                    }
                }
            }

            // Spacer before brain icon
            Item {
                width: 6
                height: 1
                visible: recordingOverlayVM.transcribing_active
            }

            // Brain badge when transcribing a chunk
            Text {
                visible: recordingOverlayVM.transcribing_active
                text: "\uD83E\uDDE0"
                font.pixelSize: 14
                opacity: 0.5
                anchors.verticalCenter: parent.verticalCenter
            }
        }
    }

    Component {
        id: transcribingComponent
        Row {
            spacing: 6
            Text {
                text: "\uD83E\uDDE0"
                font.pixelSize: 16
                anchors.verticalCenter: parent.verticalCenter
            }
            Text {
                text: "Transcribing..."
                color: "#cccccc"
                font.pixelSize: 13
                anchors.verticalCenter: parent.verticalCenter
            }
        }
    }
}
