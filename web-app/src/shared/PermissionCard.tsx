import { observer } from "mobx-react-lite";
import { useState } from "react";
import type { PermissionRequestVS } from "./entities";

export const PermissionCard = observer(function PermissionCard({
  permission,
  sessionTitle,
  decided,
  disabled,
  onDecide,
}: {
  permission: PermissionRequestVS;
  sessionTitle: string;
  decided: boolean;
  disabled: boolean;
  onDecide: (permissionId: string, decision: "approve" | "deny", note: string) => void;
}) {
  const [note, setNote] = useState("");
  const isDisabled = decided || disabled;
  return (
    <section className="card perm-card" style={{ marginBottom: 0 }}>
      <h3>Permission needed · {sessionTitle}</h3>
      <p style={{ margin: "0 0 10px" }}>{permission.action_summary}</p>
      <input
        type="text"
        placeholder="Optional note or correction"
        value={note}
        disabled={isDisabled}
        onChange={(e) => setNote(e.target.value)}
        style={{ marginBottom: 8 }}
      />
      <div className="row">
        <button
          className="approve"
          disabled={isDisabled}
          onClick={() => onDecide(permission.id, "approve", note)}
        >
          {decided ? "Sent…" : "Approve"}
        </button>
        <button
          className="deny"
          disabled={isDisabled}
          onClick={() => onDecide(permission.id, "deny", note)}
        >
          Deny
        </button>
      </div>
    </section>
  );
});
