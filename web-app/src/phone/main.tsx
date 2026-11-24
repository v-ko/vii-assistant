import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import type { LinkStatus } from "sivkit/peers/peerLink";
import type { SignalingStatus } from "sivkit/peers/xmppSignaling";
import { AgentControlLink, type AgentControlView } from "./agentLink";
import type { AgentSessionData, PermissionRequestData } from "./entities";
import {
  type AudioDevice,
  type AudioDevices,
  audioDevices,
  cancelListening,
  hasNativeVoice,
  onAudioDevicesChanged,
  onSttPartial,
  onSttResult,
  onSttState,
  onTtsDone,
  onTtsError,
  onTtsStart,
  setAudioDevice,
  setInSession,
  speak,
  startListening,
  stopSpeaking,
} from "./native";
import { canScanQrCodes, scanQrCode } from "./scan";
import { forgetPairing, loadPairing, startPhone } from "./session";
import { formatInterruptPrompt, SpeechBatcher, VoiceReplyTracker } from "./speech";

function QrScanner({
  onCode,
  onError,
}: {
  onCode: (text: string) => void;
  onError: (error: unknown) => void;
}) {
  const video = useRef<HTMLVideoElement>(null);
  useEffect(() => scanQrCode(video.current!, onCode, onError), []);
  return <video ref={video} muted playsInline />;
}

function PermissionCard({
  permission,
  sessionTitle,
  decided,
  synced,
  onDecide,
}: {
  permission: PermissionRequestData;
  sessionTitle: string;
  decided: boolean;
  synced: boolean;
  onDecide: (permissionId: string, decision: "approve" | "deny", note: string) => void;
}) {
  const [note, setNote] = useState("");
  const disabled = decided || !synced;
  return (
    <section className="card perm-card">
      <h3>Permission needed · {sessionTitle}</h3>
      <p style={{ margin: "0 0 10px" }}>{permission.action_summary}</p>
      <input
        type="text"
        placeholder="Optional note or correction"
        value={note}
        disabled={disabled}
        onChange={(e) => setNote(e.target.value)}
        style={{ marginBottom: 8 }}
      />
      <div className="row">
        <button
          className="approve"
          disabled={disabled}
          onClick={() => onDecide(permission.id, "approve", note)}
        >
          {decided ? "Sent…" : "Approve"}
        </button>
        <button
          className="deny"
          disabled={disabled}
          onClick={() => onDecide(permission.id, "deny", note)}
        >
          Deny
        </button>
      </div>
    </section>
  );
}

function SettingsDrawer({
  lines,
  onPair,
  onForget,
  onClose,
}: {
  lines: string[];
  onPair: (text: string) => void;
  onForget: () => void;
  onClose: () => void;
}) {
  const [pairingText, setPairingText] = useState("");
  const [scanning, setScanning] = useState(false);
  const [scanError, setScanError] = useState("");
  const pairing = loadPairing();

  return (
    <section className="card">
      <div className="row between" style={{ marginBottom: 8 }}>
        <strong>Settings &amp; pairing</strong>
        <button className="ghost" onClick={onClose}>
          Close
        </button>
      </div>
      {pairing ? (
        <div className="row between" style={{ marginBottom: 10 }}>
          <span className="muted">
            Paired with <strong>{pairing.desktop.name}</strong>
          </span>
          <button className="deny" onClick={onForget}>
            Forget
          </button>
        </div>
      ) : (
        <p className="muted" style={{ marginTop: 0 }}>
          No desktop paired yet. Scan the QR code from vii settings or paste the pairing text.
        </p>
      )}

      {canScanQrCodes && !scanning && (
        <button
          className="primary"
          onClick={() => {
            setScanError("");
            setScanning(true);
          }}
          style={{ marginBottom: 8 }}
        >
          Scan pairing QR code
        </button>
      )}
      {scanning && (
        <div>
          <QrScanner
            onCode={(text) => {
              setScanning(false);
              onPair(text);
            }}
            onError={(err) => {
              setScanning(false);
              setScanError(String(err));
            }}
          />
          <button className="ghost" onClick={() => setScanning(false)} style={{ marginTop: 6 }}>
            Cancel scan
          </button>
        </div>
      )}
      {scanError && <p className="muted">Camera error: {scanError}</p>}

      <textarea
        placeholder="Paste pairing JSON from vii"
        value={pairingText}
        onChange={(e) => setPairingText(e.target.value)}
      />
      <div className="row" style={{ marginTop: 8 }}>
        <button
          className="primary"
          disabled={!pairingText.trim()}
          onClick={() => {
            onPair(pairingText);
            setPairingText("");
          }}
        >
          Pair &amp; connect
        </button>
      </div>

      <pre className="log">{lines.slice(-40).join("\n") || "No log entries yet."}</pre>
    </section>
  );
}

const deviceLabel = (device: AudioDevice) =>
  device.kind === "phone"
    ? "Phone"
    : device.kind === "speaker"
      ? "Speaker"
      : device.name || "Headphones";

function AudioDeviceBar() {
  const [found, setFound] = useState<AudioDevices | null>(null);
  useEffect(() => {
    const load = () => audioDevices()?.then(setFound, () => {});
    audioDevices()?.then((start) => {
      const saved = localStorage.getItem("audioDevice");
      const chosen = start.devices.find((d) => d.kind === saved);
      const headphones = start.devices.some((d) => d.kind === "headphones");
      if (chosen && !headphones && chosen.id !== start.current) {
        setAudioDevice(chosen.id)?.then(load, () => setFound(start));
      } else {
        setFound(start);
      }
    }, () => {});
    const handle = onAudioDevicesChanged(load);
    return () => void handle?.remove();
  }, []);

  if (!found || found.devices.length < 2) return null;
  return (
    <div className="row" style={{ marginBottom: 10 }}>
      {found.devices.map((device) => (
        <button
          key={device.id}
          className={`chip ${device.id === found.current ? "chosen" : ""}`}
          onClick={() => {
            localStorage.setItem("audioDevice", device.kind);
            setAudioDevice(device.id)?.catch(() => {});
          }}
        >
          {deviceLabel(device)}
        </button>
      ))}
    </div>
  );
}

function SessionDetail({
  session,
  permissions,
  decidedIds,
  synced,
  onBack,
  onSend,
  onCancel,
  onDecide,
}: {
  session: AgentSessionData;
  permissions: PermissionRequestData[];
  decidedIds: Set<string>;
  synced: boolean;
  onBack: () => void;
  onSend: (text: string) => void;
  onCancel: () => void;
  onDecide: (permissionId: string, decision: "approve" | "deny", note: string) => void;
}) {
  const native = hasNativeVoice();
  const [prompt, setPrompt] = useState("");
  const [partial, setPartial] = useState("");
  const [listening, setListening] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [voiceError, setVoiceError] = useState("");
  const [interruptWords, setInterruptWords] = useState<string[]>([]);
  const [autoSpeak, setAutoSpeak] = useState(
    () => native && localStorage.getItem("autoSpeak") !== "false",
  );

  const batcherRef = useRef(new SpeechBatcher());
  const trackerRef = useRef(new VoiceReplyTracker());
  const spokenMsgRef = useRef(session.last_message);
  const prevStatusRef = useRef(session.status);

  // Foreground service + proximity screen-off while inside a session on Android.
  useEffect(() => {
    if (!native) return;
    setInSession(true, session.title || "Agent session")?.catch(() => {});
    return () => {
      cancelListening()?.catch(() => {});
      stopSpeaking()?.catch(() => {});
      setInSession(false)?.catch(() => {});
    };
  }, [native, session.id]);

  // Native STT & TTS event listeners.
  useEffect(() => {
    if (!native) return;
    const hPartial = onSttPartial((text) => setPartial(text));
    const hResult = onSttResult((text) => {
      setPartial("");
      if (!text) return;
      setPrompt((old) => (old.trim() ? `${old.trim()} ${text}` : text));
    });
    const hState = onSttState(({ listening: isListening, error }) => {
      setListening(isListening);
      if (error) setVoiceError(error);
    });
    const hStart = onTtsStart((id) => {
      trackerRef.current.markStarted(id);
      setSpeaking(trackerRef.current.isSpeaking);
    });
    const hDone = onTtsDone((id) => {
      trackerRef.current.markDone(id);
      setSpeaking(trackerRef.current.isSpeaking);
    });
    const hErr = onTtsError((id) => {
      trackerRef.current.markFailed(id);
      setSpeaking(trackerRef.current.isSpeaking);
    });
    return () => {
      void hPartial?.remove();
      void hResult?.remove();
      void hState?.remove();
      void hStart?.remove();
      void hDone?.remove();
      void hErr?.remove();
    };
  }, [native]);

  // Stream newly arrived reply text into on-device TTS sentence by sentence.
  useEffect(() => {
    const msg = session.last_message;
    // Never speak over active dictation; still advance spokenMsgRef so skipped text isn't read later.
    if (!native || !autoSpeak || listening) {
      spokenMsgRef.current = msg;
      prevStatusRef.current = session.status;
      return;
    }

    // Detect a new turn whenever last_message no longer extends the previously spoken prefix.
    if (!msg.startsWith(spokenMsgRef.current)) {
      batcherRef.current.reset();
      trackerRef.current.reset();
      spokenMsgRef.current = "";
    }

    const speakSentences = (sentences: string[]) => {
      for (const sentence of sentences) {
        const id = trackerRef.current.enqueue(sentence);
        setSpeaking(true);
        speak(id, sentence)?.catch(() => {
          trackerRef.current.markFailed(id);
          setSpeaking(trackerRef.current.isSpeaking);
        });
      }
    };

    if (msg.length > spokenMsgRef.current.length) {
      const delta = msg.slice(spokenMsgRef.current.length);
      spokenMsgRef.current = msg;
      speakSentences(batcherRef.current.feed(delta));
    }

    if (prevStatusRef.current === "running" && session.status !== "running") {
      speakSentences(batcherRef.current.flush());
    }
    prevStatusRef.current = session.status;
  }, [native, autoSpeak, listening, session.last_message, session.status]);

  const draftText = [prompt.trim(), partial.trim()].filter(Boolean).join(" ");
  const isRunning = session.status === "running" || session.status === "inputNeeded";

  const handleSpeak = () => {
    setVoiceError("");
    batcherRef.current.reset();
    if (speaking) {
      stopSpeaking()?.catch(() => {});
      const heard = trackerRef.current.interrupt();
      if (heard.length > 0) setInterruptWords(heard);
      setSpeaking(false);
    }
    startListening()?.catch((err) => setVoiceError(String(err)));
  };

  const handleCancelDraft = () => {
    cancelListening()?.catch(() => {});
    setListening(false);
    setPrompt("");
    setPartial("");
    setVoiceError("");
  };

  const handleSend = () => {
    if (!draftText) return;
    if (listening) {
      cancelListening()?.catch(() => {});
      setListening(false);
    }
    const payload = formatInterruptPrompt(draftText, interruptWords);
    onSend(payload);
    setPrompt("");
    setPartial("");
    setInterruptWords([]);
    setVoiceError("");
  };

  const handleStop = () => {
    if (speaking) {
      stopSpeaking()?.catch(() => {});
      const heard = trackerRef.current.interrupt();
      if (heard.length > 0) setInterruptWords(heard);
      setSpeaking(false);
    }
    batcherRef.current.reset();
    if (isRunning) onCancel();
  };

  return (
    <div>
      <div className="row between" style={{ marginBottom: 10 }}>
        <button className="ghost" onClick={onBack}>
          ← Sessions
        </button>
        <div className="row">
          {native && (
            <button
              className={`chip ${autoSpeak ? "chosen" : ""}`}
              onClick={() => {
                const next = !autoSpeak;
                setAutoSpeak(next);
                localStorage.setItem("autoSpeak", String(next));
                if (!next) {
                  stopSpeaking()?.catch(() => {});
                  trackerRef.current.reset();
                  setSpeaking(false);
                }
              }}
            >
              {autoSpeak ? "Voice on" : "Voice off"}
            </button>
          )}
          <span className={`pill ${session.status}`}>{session.status}</span>
        </div>
      </div>

      <h2 style={{ margin: "0 0 4px", fontSize: 19 }}>{session.title || "New session"}</h2>
      {session.working_directory && (
        <p className="muted" style={{ margin: "0 0 10px" }}>
          {session.working_directory}
        </p>
      )}

      {native && <AudioDeviceBar />}

      {permissions.map((perm) => (
        <PermissionCard
          key={perm.id}
          permission={perm}
          sessionTitle={session.title || "Session"}
          decided={decidedIds.has(perm.id)}
          synced={synced}
          onDecide={onDecide}
        />
      ))}

      <section className="card">
        <div className="row between" style={{ marginBottom: 6 }}>
          <span className="muted">Last message</span>
          {speaking && <span className="pill running">Speaking…</span>}
        </div>
        <div className="reply">
          {session.last_message || <span className="muted">No reply yet.</span>}
        </div>
      </section>

      <section className="card">
        {listening && (
          <div className="muted" style={{ marginBottom: 6 }}>
            <span className="recording-dot" />
            Listening… tap Send when done.
          </div>
        )}
        {interruptWords.length > 0 && (
          <div className="muted" style={{ marginBottom: 6 }}>
            Interrupt context attached ({interruptWords.length} words)
          </div>
        )}
        {voiceError && (
          <div className="muted" style={{ marginBottom: 6, color: "var(--red)" }}>
            {voiceError}
          </div>
        )}
        <textarea
          placeholder={listening ? "Listening…" : "Message the agent…"}
          value={partial ? `${prompt}${prompt.trim() ? " " : ""}${partial}` : prompt}
          onChange={(e) => {
            setPartial("");
            setPrompt(e.target.value);
          }}
        />
        <div className="row" style={{ marginTop: 8 }}>
          {native && !listening && (
            <button className="approve" disabled={!synced} onClick={handleSpeak}>
              Speak
            </button>
          )}
          <button
            className="primary"
            disabled={!synced || !draftText}
            onClick={handleSend}
          >
            Send
          </button>
          {(listening || draftText) && (
            <button className="ghost" onClick={handleCancelDraft}>
              Cancel
            </button>
          )}
          {(isRunning || speaking) && (
            <button className="warn" disabled={!synced && isRunning} onClick={handleStop}>
              Stop
            </button>
          )}
        </div>
      </section>
    </div>
  );
}

function App() {
  const [lines, setLines] = useState<string[]>([]);
  const [pairingOffer, setPairingOffer] = useState("");
  const [connectSeq, setConnectSeq] = useState(() => (loadPairing() ? 1 : 0));
  const [showSettings, setShowSettings] = useState(() => !loadPairing());
  const [signalingStatus, setSignalingStatus] = useState<SignalingStatus>("offline");
  const [linkStatus, setLinkStatus] = useState<LinkStatus>("offline");
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);
  const [view, setView] = useState<AgentControlView>({
    synced: false,
    sessions: [],
    permissions: [],
    decidedPermissionIds: new Set(),
  });
  const controlRef = useRef<AgentControlLink | null>(null);

  useEffect(() => {
    if (connectSeq === 0) return;
    const log = (line: string) => setLines((old) => [...old.slice(-80), line]);
    const stop = startPhone(pairingOffer, {
      log,
      onSignalingStatus: setSignalingStatus,
      onLinkStatus: setLinkStatus,
      onDataChannel: (channel) => {
        controlRef.current?.close();
        const link = new AgentControlLink(channel, log, (next) => {
          if (controlRef.current === link) setView(next);
        });
        controlRef.current = link;
      },
    });
    return () => {
      stop();
      controlRef.current?.close();
      controlRef.current = null;
      setView({
        synced: false,
        sessions: [],
        permissions: [],
        decidedPermissionIds: new Set(),
      });
    };
  }, [connectSeq]);

  const statusLabel = view.synced
    ? "Synced"
    : linkStatus !== "offline"
      ? `Link ${linkStatus}`
      : signalingStatus !== "offline"
        ? `XMPP ${signalingStatus}`
        : loadPairing()
          ? "Offline"
          : "Not paired";
  const dotClass = view.synced
    ? "online"
    : signalingStatus === "connecting" || linkStatus === "connecting" || linkStatus === "reconnecting"
      ? "connecting"
      : "";

  const sessionMap = new Map(view.sessions.map((s) => [s.id, s]));
  const selectedSession = selectedSessionId ? sessionMap.get(selectedSessionId) ?? null : null;

  const folders = new Map<string, AgentSessionData[]>();
  for (const session of [...view.sessions].sort((a, b) =>
    b.modified_at.localeCompare(a.modified_at),
  )) {
    const key = session.working_directory || "Other";
    folders.set(key, [...(folders.get(key) ?? []), session]);
  }

  return (
    <main>
      <header className="topbar">
        <div className="brand">
          <span className={`dot ${dotClass}`} />
          <span>Vii</span>
          <span className="muted">{statusLabel}</span>
          {view.permissions.length > 0 && (
            <span className="pill inputNeeded">{view.permissions.length} pending</span>
          )}
        </div>
        <button className="ghost" onClick={() => setShowSettings((v) => !v)}>
          {showSettings ? "Done" : "Settings"}
        </button>
      </header>

      {showSettings && (
        <SettingsDrawer
          lines={lines}
          onPair={(text) => {
            setPairingOffer(text);
            setShowSettings(false);
            setConnectSeq((n) => n + 1);
          }}
          onForget={() => {
            forgetPairing();
            setPairingOffer("");
            setConnectSeq(0);
            setSignalingStatus("offline");
            setLinkStatus("offline");
            setSelectedSessionId(null);
            setLines([]);
          }}
          onClose={() => setShowSettings(false)}
        />
      )}

      {selectedSession ? (
        <SessionDetail
          session={selectedSession}
          permissions={view.permissions.filter((p) => p.session_id === selectedSession.id)}
          decidedIds={view.decidedPermissionIds}
          synced={view.synced}
          onBack={() => setSelectedSessionId(null)}
          onSend={(text) => controlRef.current?.sendPrompt(selectedSession.id, text)}
          onCancel={() => controlRef.current?.cancelTurn(selectedSession.id)}
          onDecide={(id, decision, note) =>
            controlRef.current?.decidePermission(id, decision, note)
          }
        />
      ) : (
        <div>
          {view.permissions.map((perm) => (
            <PermissionCard
              key={perm.id}
              permission={perm}
              sessionTitle={sessionMap.get(perm.session_id)?.title || "Agent session"}
              decided={view.decidedPermissionIds.has(perm.id)}
              synced={view.synced}
              onDecide={(id, decision, note) =>
                controlRef.current?.decidePermission(id, decision, note)
              }
            />
          ))}

          {!view.synced && loadPairing() && (
            <section className="card">
              <div className="muted">Connecting to desktop…</div>
              <pre className="log">{lines.slice(-8).join("\n") || "Starting…"}</pre>
            </section>
          )}
          {view.synced && view.sessions.length === 0 && (
            <p className="muted">No active agent sessions on the desktop.</p>
          )}

          {[...folders]
            .sort(([a], [b]) => a.localeCompare(b))
            .map(([folder, items]) => (
              <div key={folder}>
                <div className="workspace-title">{folder}</div>
                {items.map((session) => {
                  const hasPerm = view.permissions.some((p) => p.session_id === session.id);
                  return (
                    <button
                      key={session.id}
                      className="session-item"
                      onClick={() => setSelectedSessionId(session.id)}
                    >
                      <div>
                        <div className="session-title">{session.title || "New session"}</div>
                        {session.last_message && (
                          <div className="muted">
                            {session.last_message.slice(0, 80)}
                            {session.last_message.length > 80 ? "…" : ""}
                          </div>
                        )}
                      </div>
                      <span className={`pill ${hasPerm ? "inputNeeded" : session.status}`}>
                        {hasPerm ? "permission" : session.status}
                      </span>
                    </button>
                  );
                })}
              </div>
            ))}
        </div>
      )}
    </main>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
