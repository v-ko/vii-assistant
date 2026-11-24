// Phone-side sivkit store synchronized with vii over the WebRTC data channel.
import { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import { dataChannelTransport, WebSocketSyncService } from "sivkit/storage/sync/WebSocketSyncService";
import {
  AgentSession,
  type AgentSessionData,
  PHONE_COMMAND_ID,
  PermissionDecision,
  PermissionRequest,
  type PermissionRequestData,
  PhoneCommand,
} from "./entities";

export type AgentControlView = {
  synced: boolean;
  sessions: AgentSessionData[];
  permissions: PermissionRequestData[];
  decidedPermissionIds: Set<string>;
};

type Log = (line: string) => void;

export class AgentControlLink {
  private readonly store = new InMemoryStore();
  private readonly sync: WebSocketSyncService;
  private readonly onChange: (view: AgentControlView) => void;
  private readonly log: Log;
  private synced = false;
  private closed = false;
  private seq = 0;

  constructor(channel: RTCDataChannel, log: Log, onChange: (view: AgentControlView) => void) {
    this.log = log;
    this.onChange = onChange;
    this.sync = new WebSocketSyncService({
      role: "receiver",
      transport: dataChannelTransport(channel),
      onDisconnected: () => {
        if (this.closed) return;
        this.synced = false;
        this.log("agent store disconnected");
        this.emit();
      },
    });
    this.sync.setStore(this.store);

    this.store.addOnChangesCallback((delta, origin) => {
      if (origin !== "remote" && this.synced) {
        this.sync.pushDelta(delta).catch((err) => this.log(`sync push failed: ${err}`));
      }
      this.emit();
    });

    this.sync.initialize().then(
      () => {
        if (this.closed) return;
        const existingCmd = this.store.findOne({ id: PHONE_COMMAND_ID });
        if (existingCmd instanceof PhoneCommand) {
          this.seq = existingCmd.seq;
        }
        this.synced = true;
        this.log("agent store synced");
        this.emit();
      },
      (err) => {
        if (!this.closed) this.log(`agent sync failed: ${err}`);
      },
    );
  }

  sendPrompt(sessionId: string, text: string): void {
    const trimmed = text.trim();
    if (!trimmed) return;
    this.writeCommand(sessionId, "prompt", trimmed);
  }

  cancelTurn(sessionId: string): void {
    this.writeCommand(sessionId, "cancel", "");
  }

  decidePermission(permissionId: string, decision: "approve" | "deny", note: string): void {
    const id = `decision:${permissionId}`;
    const entity = new PermissionDecision({
      id,
      permission_id: permissionId,
      decision,
      note: note.trim(),
    });
    if (this.store.findOne({ id })) {
      this.store.updateOne(entity);
    } else {
      this.store.insertOne(entity);
    }
  }

  close(): void {
    this.closed = true;
    this.synced = false;
    this.sync.dispose();
  }

  private writeCommand(sessionId: string, kind: "prompt" | "cancel", text: string): void {
    this.seq += 1;
    const cmd = new PhoneCommand({
      id: PHONE_COMMAND_ID,
      seq: this.seq,
      session_id: sessionId,
      kind,
      text,
    });
    if (this.store.findOne({ id: PHONE_COMMAND_ID })) {
      this.store.updateOne(cmd);
    } else {
      this.store.insertOne(cmd);
    }
  }

  private emit(): void {
    const sessions: AgentSessionData[] = [];
    const permissions: PermissionRequestData[] = [];
    const decidedPermissionIds = new Set<string>();
    for (const entity of this.store.find({})) {
      if (entity instanceof AgentSession) {
        sessions.push({
          id: entity.id,
          parent_id: entity.parentId,
          backend: entity.backend,
          external_id: entity.external_id,
          title: entity.title,
          status: entity.status,
          provider: entity.provider,
          working_directory: entity.working_directory,
          modified_at: entity.modified_at,
          last_message: entity.last_message,
        });
      } else if (entity instanceof PermissionRequest && entity.status === "pending") {
        permissions.push({
          id: entity.id,
          parent_id: entity.parentId,
          session_id: entity.session_id,
          request_id: entity.request_id,
          action_summary: entity.action_summary,
          status: entity.status,
          created_at: entity.created_at,
        });
      } else if (entity instanceof PermissionDecision) {
        decidedPermissionIds.add(entity.permission_id);
      }
    }
    this.onChange({
      synced: this.synced,
      sessions,
      permissions,
      decidedPermissionIds,
    });
  }
}
