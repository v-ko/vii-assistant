import { observer } from "mobx-react-lite";
import type { AgentSessionVS, PermissionRequestVS } from "./entities";

export const SessionRoster = observer(function SessionRoster({
  sessionsByWorkspace,
  pendingPermissions,
  selectedSessionId,
  onSelect,
  emptyMessage = "No active agent sessions.",
}: {
  sessionsByWorkspace: [string, AgentSessionVS[]][];
  pendingPermissions: PermissionRequestVS[];
  selectedSessionId: string | null;
  onSelect: (sessionId: string) => void;
  emptyMessage?: string;
}) {
  if (sessionsByWorkspace.length === 0) {
    return <p className="muted">{emptyMessage}</p>;
  }

  return (
    <div className="session-roster">
      {sessionsByWorkspace.map(([folder, items]) => (
        <div key={folder} className="workspace-group">
          <div className="workspace-title">{folder}</div>
          {items.map((session) => {
            const hasPerm = pendingPermissions.some((p) => p.session_id === session.id);
            const selected = session.id === selectedSessionId;
            return (
              <button
                key={session.id}
                className={`session-item ${selected ? "selected" : ""}`}
                onClick={() => onSelect(session.id)}
              >
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div className="session-title">{session.title || "New session"}</div>
                  {session.last_message && (
                    <div className="muted session-preview">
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
  );
});
