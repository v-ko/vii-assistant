import { observer } from "mobx-react-lite";
import { useState } from "react";
import type { AgentSessionVS, PermissionRequestVS } from "./entities";

type RosterFilter = "active" | "attention" | "settled" | "all";
type RosterGroupMode = "recent" | "workspace";

function loadFilter(): RosterFilter {
  try {
    const raw = localStorage.getItem("vii.rosterFilter");
    if (raw === "active" || raw === "attention" || raw === "settled" || raw === "all") {
      return raw;
    }
  } catch {
    // ignore storage errors
  }
  return "active";
}

function loadGroupMode(): RosterGroupMode {
  try {
    const raw = localStorage.getItem("vii.rosterGroupMode");
    if (raw === "recent" || raw === "workspace") return raw;
  } catch {
    // ignore storage errors
  }
  return "recent";
}

function compareSessions(a: AgentSessionVS, b: AgentSessionVS): number {
  if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
  return b.modified_at.localeCompare(a.modified_at) || a.title.localeCompare(b.title);
}

function workspaceLabel(path: string): string {
  if (!path) return "Other";
  const parts = path.replace(/\/+$/, "").split("/");
  return parts[parts.length - 1] || path;
}

export const SessionRoster = observer(function SessionRoster({
  sessionsByWorkspace,
  pendingPermissions,
  unreadVoiceCounts,
  selectedSessionId,
  onSelect,
  emptyMessage = "No active agent sessions.",
}: {
  sessionsByWorkspace: [string, AgentSessionVS[]][];
  pendingPermissions: PermissionRequestVS[];
  unreadVoiceCounts?: Map<string, number>;
  selectedSessionId: string | null;
  onSelect: (sessionId: string) => void;
  emptyMessage?: string;
}) {
  const [filter, setFilter] = useState<RosterFilter>(loadFilter);
  const [groupMode, setGroupMode] = useState<RosterGroupMode>(loadGroupMode);

  const setAndSaveFilter = (next: RosterFilter) => {
    setFilter(next);
    try {
      localStorage.setItem("vii.rosterFilter", next);
    } catch {
      // ignore
    }
  };

  const setAndSaveGroupMode = (next: RosterGroupMode) => {
    setGroupMode(next);
    try {
      localStorage.setItem("vii.rosterGroupMode", next);
    } catch {
      // ignore
    }
  };

  const allSessions = sessionsByWorkspace.flatMap(([, items]) => items);
  if (allSessions.length === 0) {
    return <p className="muted">{emptyMessage}</p>;
  }

  const permSessionIds = new Set(pendingPermissions.map((p) => p.session_id));

  const filtered = allSessions
    .filter((s) => {
      const hasPerm = permSessionIds.has(s.id);
      if (filter === "active") {
        return !s.settled && !s.snoozed && !s.is_subagent;
      }
      if (filter === "attention") {
        const unreadVoice = unreadVoiceCounts?.get(s.id) ?? 0;
        return (
          hasPerm ||
          unreadVoice > 0 ||
          s.status === "inputNeeded" ||
          s.status === "running" ||
          s.status === "error"
        );
      }
      if (filter === "settled") {
        return s.settled || s.snoozed;
      }
      return true;
    })
    .sort(compareSessions);

  const renderRow = (session: AgentSessionVS, showWorkspace: boolean) => {
    const hasPerm = permSessionIds.has(session.id);
    const selected = session.id === selectedSessionId;
    return (
      <button
        key={session.id}
        className={`session-item ${selected ? "selected" : ""}`}
        onClick={() => onSelect(session.id)}
      >
        <div style={{ minWidth: 0, flex: 1 }}>
          <div className="session-title">
            {session.pinned ? "📌 " : ""}
            {session.title || "New session"}
          </div>
          {session.last_message ? (
            <div className="muted session-preview">
              {session.last_message.slice(0, 80)}
              {session.last_message.length > 80 ? "…" : ""}
            </div>
          ) : showWorkspace ? (
            <div className="muted session-preview">
              {workspaceLabel(session.working_directory)}
            </div>
          ) : null}
          {showWorkspace && session.last_message && (
            <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
              {workspaceLabel(session.working_directory)}
            </div>
          )}
        </div>
        <div className="row" style={{ gap: 4, flexShrink: 0 }}>
          {(unreadVoiceCounts?.get(session.id) ?? 0) > 0 && (
            <span className="pill running" title="Unplayed voice reply">
              🔊 {unreadVoiceCounts!.get(session.id)}
            </span>
          )}
          {session.settled && <span className="pill">settled</span>}
          {session.is_subagent && <span className="pill">sub</span>}
          <span className={`pill ${hasPerm ? "inputNeeded" : session.status}`}>
            {hasPerm ? "permission" : session.status}
          </span>
        </div>
      </button>
    );
  };

  const grouped: [string, AgentSessionVS[]][] = [];
  if (groupMode === "workspace") {
    const byFolder = new Map<string, AgentSessionVS[]>();
    for (const s of filtered) {
      const key = s.working_directory || "Other";
      const list = byFolder.get(key) ?? [];
      list.push(s);
      byFolder.set(key, list);
    }
    grouped.push(
      ...[...byFolder.entries()].sort(([, itemsA], [, itemsB]) =>
        compareSessions(itemsA[0], itemsB[0]),
      ),
    );
  }

  return (
    <div className="session-roster">
      <div
        className="row between"
        style={{ marginBottom: 8, gap: 6, flexWrap: "wrap" }}
      >
        <div className="row" style={{ gap: 4 }}>
          {(
            [
              ["active", "Active"],
              ["attention", "Busy"],
              ["settled", "Settled"],
              ["all", "All"],
            ] as [RosterFilter, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`chip ${filter === id ? "chosen" : ""}`}
              onClick={() => setAndSaveFilter(id)}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="chip"
          onClick={() =>
            setAndSaveGroupMode(groupMode === "recent" ? "workspace" : "recent")
          }
          title="Switch between recent (T3-style) and workspace-grouped order"
        >
          {groupMode === "recent" ? "Recent" : "Folders"}
        </button>
      </div>

      {filtered.length === 0 ? (
        <p className="muted">No matching sessions in this filter.</p>
      ) : groupMode === "recent" ? (
        <div>{filtered.map((s) => renderRow(s, true))}</div>
      ) : (
        grouped.map(([folder, items]) => (
          <div key={folder} className="workspace-group">
            <div className="workspace-title">{folder}</div>
            {items.map((s) => renderRow(s, false))}
          </div>
        ))
      )}
    </div>
  );
});
