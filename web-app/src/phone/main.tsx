import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import type { LinkStatus } from "sivkit/peers/peerLink";
import type { SignalingStatus } from "sivkit/peers/xmppSignaling";
import { AgentControlLink, type AgentControlView } from "./agentLink";
import type { AgentSessionData, PermissionRequestData } from "./entities";
import { canScanQrCodes, scanQrCode } from "./scan";
import { forgetPairing, loadPairing, startPhone } from "./session";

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
  const [prompt, setPrompt] = useState("");
  const canCancel = session.status === "running" || session.status === "inputNeeded";

  return (
    <div>
      <div className="row between" style={{ marginBottom: 10 }}>
        <button className="ghost" onClick={onBack}>
          ← Sessions
        </button>
        <span className={`pill ${session.status}`}>{session.status}</span>
      </div>

      <h2 style={{ margin: "0 0 4px", fontSize: 19 }}>{session.title || "New session"}</h2>
      {session.working_directory && (
        <p className="muted" style={{ margin: "0 0 12px" }}>
          {session.working_directory}
        </p>
      )}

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
        <div className="muted" style={{ marginBottom: 6 }}>
          Last message
        </div>
        <div className="reply">
          {session.last_message || <span className="muted">No reply yet.</span>}
        </div>
      </section>

      <section className="card">
        <textarea
          placeholder="Message the agent…"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
        />
        <div className="row" style={{ marginTop: 8 }}>
          <button
            className="primary"
            disabled={!synced || !prompt.trim()}
            onClick={() => {
              onSend(prompt);
              setPrompt("");
            }}
          >
            Send
          </button>
          {canCancel && (
            <button className="deny" disabled={!synced} onClick={onCancel}>
              Cancel turn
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
