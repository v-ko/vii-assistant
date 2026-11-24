import { observer } from "mobx-react-lite";
import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { phoneActions } from "./actions";
import { AgentControlLink } from "./agentLink";
import {
  type AudioDevice,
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
import {
  type AgentSessionVS,
  type PermissionRequestVS,
  PhoneAppViewState,
} from "./viewState";

const appState = new PhoneAppViewState(hasNativeVoice());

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

const PermissionCard = observer(function PermissionCard({
  permission,
  sessionTitle,
  decided,
  synced,
  onDecide,
}: {
  permission: PermissionRequestVS;
  sessionTitle: string;
  decided: boolean;
  synced: boolean;
  onDecide: (permissionId: string, decision: "approve" | "deny", note: string) => void;
}) {
  const [note, setNote] = useState("");
  const disabled = decided || !synced;
  return (
    <section className="card perm-card" style={{ marginBottom: 0 }}>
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
});

const SettingsDrawer = observer(function SettingsDrawer({
  state,
  onPair,
  onForget,
}: {
  state: PhoneAppViewState;
  onPair: (text: string) => void;
  onForget: () => void;
}) {
  const [pairingText, setPairingText] = useState("");
  const [scanning, setScanning] = useState(false);
  const [scanError, setScanError] = useState("");
  const pairing = loadPairing();

  return (
    <section className="card">
      <div className="row between" style={{ marginBottom: 8 }}>
        <strong>Settings &amp; pairing</strong>
        <button className="ghost" onClick={() => phoneActions.setShowSettings(state, false)}>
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

      <pre className="log">{state.lines.slice(-40).join("\n") || "No log entries yet."}</pre>
    </section>
  );
});

const deviceLabel = (device: AudioDevice) =>
  device.kind === "phone"
    ? "Phone"
    : device.kind === "speaker"
      ? "Speaker"
      : device.name || "Bluetooth";

function DeviceIcon({ kind }: { kind: AudioDevice["kind"] }) {
  if (kind === "phone") {
    return (
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6A19.79 19.79 0 0 1 2.12 4.18 2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72c.12.96.36 1.9.7 2.81a2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45c.91.34 1.85.58 2.81.7A2 2 0 0 1 22 16.92z" />
      </svg>
    );
  }
  if (kind === "speaker") {
    return (
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
        <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
        <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
      </svg>
    );
  }
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M3 18v-6a9 9 0 0 1 18 0v6" />
      <path d="M21 19a2 2 0 0 1-2 2h-1a2 2 0 0 1-2-2v-3a2 2 0 0 1 2-2h3z" />
      <path d="M3 19a2 2 0 0 0 2 2h1a2 2 0 0 0 2-2v-3a2 2 0 0 0-2-2H3z" />
    </svg>
  );
}

function VoiceIcon({ on }: { on: boolean }) {
  return on ? (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
      <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
      <line x1="12" y1="19" x2="12" y2="23" />
      <line x1="8" y1="23" x2="16" y2="23" />
    </svg>
  ) : (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
      <line x1="23" y1="9" x2="17" y2="15" />
      <line x1="17" y1="9" x2="23" y2="15" />
    </svg>
  );
}

const CallAudioBar = observer(function CallAudioBar({
  state,
  onToggleAutoSpeak,
}: {
  state: PhoneAppViewState;
  onToggleAutoSpeak: () => void;
}) {
  useEffect(() => {
    const load = () =>
      audioDevices()?.then((found) => phoneActions.setAudioDevices(state, found), () => {});
    audioDevices()?.then((start) => {
      const saved = localStorage.getItem("audioDevice");
      const chosen = start.devices.find((d) => d.kind === saved);
      const headphones = start.devices.some((d) => d.kind === "headphones");
      if (chosen && !headphones && chosen.id !== start.current) {
        setAudioDevice(chosen.id)?.then(load, () => phoneActions.setAudioDevices(state, start));
      } else {
        phoneActions.setAudioDevices(state, start);
      }
    }, () => {});
    const handle = onAudioDevicesChanged(load);
    return () => void handle?.remove();
  }, [state]);

  const found = state.audioDevices;
  const devices = found && found.devices.length >= 2 ? found.devices : [];
  return (
    <div className="call-icon-bar">
      {devices.map((device) => {
        const chosen = device.id === found?.current;
        return (
          <button
            key={device.id}
            className={`icon-action ${chosen ? "chosen" : ""}`}
            onClick={() => {
              localStorage.setItem("audioDevice", device.kind);
              setAudioDevice(device.id)?.catch(() => {});
            }}
          >
            <span className="circle">
              <DeviceIcon kind={device.kind} />
            </span>
            <span>{deviceLabel(device)}</span>
          </button>
        );
      })}
      <button
        className={`icon-action ${state.autoSpeak ? "chosen" : ""}`}
        onClick={onToggleAutoSpeak}
      >
        <span className="circle">
          <VoiceIcon on={state.autoSpeak} />
        </span>
        <span>{state.autoSpeak ? "TTS on" : "TTS off"}</span>
      </button>
    </div>
  );
});

const SessionDetail = observer(function SessionDetail({
  state,
  session,
  onSend,
  onCancel,
  onDecide,
}: {
  state: PhoneAppViewState;
  session: AgentSessionVS;
  onSend: (text: string) => void;
  onCancel: () => void;
  onDecide: (permissionId: string, decision: "approve" | "deny", note: string) => void;
}) {
  const native = hasNativeVoice();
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

  // Native STT & TTS event listeners routed into sivkit actions.
  useEffect(() => {
    if (!native) return;
    const hPartial = onSttPartial((text) => phoneActions.setPartial(state, text));
    const hResult = onSttResult((text) => phoneActions.appendSttResult(state, text));
    const hState = onSttState(({ listening, error }) =>
      phoneActions.setSttState(state, listening, error),
    );
    const hStart = onTtsStart((id) => {
      trackerRef.current.markStarted(id);
      phoneActions.setSpeaking(state, trackerRef.current.isSpeaking);
    });
    const hDone = onTtsDone((id) => {
      trackerRef.current.markDone(id);
      phoneActions.setSpeaking(state, trackerRef.current.isSpeaking);
    });
    const hErr = onTtsError((id) => {
      trackerRef.current.markFailed(id);
      phoneActions.setSpeaking(state, trackerRef.current.isSpeaking);
    });
    return () => {
      void hPartial?.remove();
      void hResult?.remove();
      void hState?.remove();
      void hStart?.remove();
      void hDone?.remove();
      void hErr?.remove();
    };
  }, [native, state]);

  // Stream newly arrived reply text into on-device TTS sentence by sentence.
  const msg = session.last_message;
  const status = session.status;
  const autoSpeak = state.autoSpeak;
  const listening = state.listening;

  useEffect(() => {
    if (!native || !autoSpeak || listening) {
      spokenMsgRef.current = msg;
      prevStatusRef.current = status;
      return;
    }

    if (!msg.startsWith(spokenMsgRef.current)) {
      batcherRef.current.reset();
      trackerRef.current.reset();
      spokenMsgRef.current = "";
    }

    const speakSentences = (sentences: string[]) => {
      for (const sentence of sentences) {
        const id = trackerRef.current.enqueue(sentence);
        phoneActions.setSpeaking(state, true);
        speak(id, sentence)?.catch(() => {
          trackerRef.current.markFailed(id);
          phoneActions.setSpeaking(state, trackerRef.current.isSpeaking);
        });
      }
    };

    if (msg.length > spokenMsgRef.current.length) {
      const delta = msg.slice(spokenMsgRef.current.length);
      spokenMsgRef.current = msg;
      speakSentences(batcherRef.current.feed(delta));
    }

    if (prevStatusRef.current === "running" && status !== "running") {
      speakSentences(batcherRef.current.flush());
    }
    prevStatusRef.current = status;
  }, [native, autoSpeak, listening, msg, status, state]);

  const draftText = state.draftText;
  const isRunning = status === "running" || status === "inputNeeded";
  const permissions = state.selectedPermissions;

  const handleSpeak = () => {
    phoneActions.setVoiceError(state, "");
    batcherRef.current.reset();
    if (state.speaking) {
      stopSpeaking()?.catch(() => {});
      const heard = trackerRef.current.interrupt();
      if (heard.length > 0) phoneActions.setInterruptWords(state, heard);
      phoneActions.setSpeaking(state, false);
    }
    startListening()?.catch((err) => phoneActions.setVoiceError(state, String(err)));
  };

  const handlePauseListening = () => {
    cancelListening()?.catch(() => {});
    phoneActions.pauseListening(state);
  };

  const handleCancelDraft = () => {
    cancelListening()?.catch(() => {});
    phoneActions.clearDraft(state);
  };

  const handleSend = () => {
    if (!draftText) return;
    if (state.listening) {
      cancelListening()?.catch(() => {});
    }
    const payload = formatInterruptPrompt(draftText, state.interruptWords);
    onSend(payload);
    phoneActions.afterSend(state);
  };

  const handleStop = () => {
    if (state.speaking) {
      stopSpeaking()?.catch(() => {});
      const heard = trackerRef.current.interrupt();
      if (heard.length > 0) phoneActions.setInterruptWords(state, heard);
      phoneActions.setSpeaking(state, false);
    }
    batcherRef.current.reset();
    if (isRunning && state.synced) onCancel();
  };

  return (
    <div className="session-screen">
      {/* Compact session header */}
      <div className="session-header">
        <button className="ghost" onClick={() => phoneActions.selectSession(state, null)}>
          ← Back
        </button>
        <div className="session-title" style={{ flex: 1, textAlign: "center" }}>
          {session.title || "New session"}
        </div>
        <span className={`pill ${status}`}>{status}</span>
      </div>

      {/* Upper half: scrollable permissions + agent reply */}
      <div className="session-feed">
        {permissions.map((perm) => (
          <PermissionCard
            key={perm.id}
            permission={perm}
            sessionTitle={session.title || "Session"}
            decided={state.decidedPermissionIds.has(perm.id)}
            synced={state.synced}
            onDecide={onDecide}
          />
        ))}

        <section className="card reply-card">
          <div className="row between" style={{ marginBottom: 6 }}>
            <span className="muted">Agent reply</span>
            {state.speaking && <span className="pill running">Speaking…</span>}
          </div>
          <div className="reply">
            {msg || <span className="muted">No reply yet.</span>}
          </div>
        </section>
      </div>

      {/* Bottom dock: prompt line edit + big Cancel/Send + call controls */}
      <div className="session-dock">
        {(state.listening || state.interruptWords.length > 0 || state.voiceError) && (
          <div className="row between">
            {state.listening && (
              <span className="muted">
                <span className="recording-dot" />
                Listening…
              </span>
            )}
            {state.interruptWords.length > 0 && (
              <span className="muted">
                Interrupt context ({state.interruptWords.length} words)
              </span>
            )}
            {state.voiceError && (
              <span className="muted" style={{ color: "var(--red)" }}>
                {state.voiceError}
              </span>
            )}
          </div>
        )}

        <textarea
          rows={2}
          placeholder={state.listening ? "Listening…" : "Prompt…"}
          value={
            state.partial
              ? `${state.prompt}${state.prompt.trim() ? " " : ""}${state.partial}`
              : state.prompt
          }
          onChange={(e) => phoneActions.setPrompt(state, e.target.value)}
        />

        {/* Way-big Cancel / Send */}
        <div className="big-actions">
          <button
            className="big-btn"
            disabled={!state.listening && !draftText}
            onClick={handleCancelDraft}
          >
            Cancel
          </button>
          <button
            className="big-btn primary"
            disabled={!state.synced || !draftText}
            onClick={handleSend}
          >
            Send
          </button>
        </div>

        {/* Call controls: Speak / Pause + Stop */}
        {native ? (
          <div className={`call-controls ${isRunning || state.speaking ? "" : "single"}`}>
            {state.listening ? (
              <button className="call-btn warn" onClick={handlePauseListening}>
                Pause
              </button>
            ) : (
              <button
                className="call-btn approve"
                disabled={!state.synced}
                onClick={handleSpeak}
              >
                Speak
              </button>
            )}
            {(isRunning || state.speaking) && (
              <button
                className="call-btn warn"
                disabled={!state.synced && !state.speaking}
                onClick={handleStop}
              >
                Stop
              </button>
            )}
          </div>
        ) : (
          isRunning && (
            <button
              className="call-btn warn"
              disabled={!state.synced}
              onClick={handleStop}
            >
              Stop turn
            </button>
          )
        )}

        {native && (
          <CallAudioBar
            state={state}
            onToggleAutoSpeak={() => {
              const next = !state.autoSpeak;
              phoneActions.setAutoSpeak(state, next);
              if (!next) {
                stopSpeaking()?.catch(() => {});
                trackerRef.current.reset();
                phoneActions.setSpeaking(state, false);
              }
            }}
          />
        )}
      </div>
    </div>
  );
});

const App = observer(function App({ state }: { state: PhoneAppViewState }) {
  const [pairingOffer, setPairingOffer] = useState("");
  const [connectSeq, setConnectSeq] = useState(() => (loadPairing() ? 1 : 0));
  const controlRef = useRef<AgentControlLink | null>(null);

  useEffect(() => {
    if (connectSeq === 0) return;
    const log = (line: string) => phoneActions.appendLog(state, line);
    const stop = startPhone(pairingOffer, {
      log,
      onSignalingStatus: (s) => phoneActions.setSignalingStatus(state, s),
      onLinkStatus: (s) => phoneActions.setLinkStatus(state, s),
      onDataChannel: (channel) => {
        controlRef.current?.close();
        controlRef.current = new AgentControlLink(channel, state, log);
      },
    });
    return () => {
      stop();
      controlRef.current?.close();
      controlRef.current = null;
    };
  }, [connectSeq, state]);

  const selectedSession = state.selectedSession;
  const inSession = Boolean(selectedSession && !state.showSettings);

  return (
    <main className={`app-shell ${inSession ? "in-session" : ""}`}>
      {!inSession && (
        <header className="topbar">
          <div className="brand">
            <span className={`dot ${state.dotClass}`} />
            <span>Vii</span>
            <span className="muted">{state.statusLabel}</span>
            {state.pendingPermissions.length > 0 && (
              <span className="pill inputNeeded">
                {state.pendingPermissions.length} pending
              </span>
            )}
          </div>
          <button
            className="ghost"
            onClick={() => phoneActions.setShowSettings(state, !state.showSettings)}
          >
            {state.showSettings ? "Done" : "Settings"}
          </button>
        </header>
      )}

      {state.showSettings && (
        <SettingsDrawer
          state={state}
          onPair={(text) => {
            setPairingOffer(text);
            phoneActions.setPaired(state, true);
            phoneActions.setShowSettings(state, false);
            setConnectSeq((n) => n + 1);
          }}
          onForget={() => {
            forgetPairing();
            setPairingOffer("");
            setConnectSeq(0);
            phoneActions.resetForForget(state);
          }}
        />
      )}

      {selectedSession && !state.showSettings ? (
        <SessionDetail
          state={state}
          session={selectedSession}
          onSend={(text) => controlRef.current?.sendPrompt(selectedSession.id, text)}
          onCancel={() => controlRef.current?.cancelTurn(selectedSession.id)}
          onDecide={(id, decision, note) =>
            controlRef.current?.decidePermission(id, decision, note)
          }
        />
      ) : (
        <div>
          {state.pendingPermissions.map((perm) => (
            <div key={perm.id} style={{ marginBottom: 10 }}>
              <PermissionCard
                permission={perm}
                sessionTitle={state.sessionsById.get(perm.session_id)?.title || "Agent session"}
                decided={state.decidedPermissionIds.has(perm.id)}
                synced={state.synced}
                onDecide={(id, decision, note) =>
                  controlRef.current?.decidePermission(id, decision, note)
                }
              />
            </div>
          ))}

          {!state.synced && loadPairing() && (
            <section className="card">
              <div className="muted">Connecting to desktop…</div>
              <pre className="log">{state.lines.slice(-8).join("\n") || "Starting…"}</pre>
            </section>
          )}
          {state.synced && state.sessionsById.size === 0 && (
            <p className="muted">No active agent sessions on the desktop.</p>
          )}

          {state.sessionsByWorkspace.map(([folder, items]) => (
            <div key={folder}>
              <div className="workspace-title">{folder}</div>
              {items.map((session) => {
                const hasPerm = state.pendingPermissions.some((p) => p.session_id === session.id);
                return (
                  <button
                    key={session.id}
                    className="session-item"
                    onClick={() => phoneActions.selectSession(state, session.id)}
                  >
                    <div style={{ minWidth: 0 }}>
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
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App state={appState} />
  </StrictMode>,
);
