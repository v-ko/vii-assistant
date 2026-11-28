// Phone-side sivkit store synchronized with vii over the WebRTC data channel.
import { registerProjection, runInProjection } from "sivkit/registries/Projection";
import { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import { dataChannelTransport, WebSocketSyncedStore } from "sivkit/storage/sync/WebSocketSyncedStore";
import { phoneActions } from "./actions";
import { PHONE_COMMAND_ID, PhoneCommand } from "./entities";
import {
  clearProjectedPhoneStore,
  projectFullPhoneStore,
  projectPhoneDelta,
} from "./projector";
import type { PhoneAppViewState } from "./viewState";

type Log = (line: string) => void;

export class AgentControlLink {
  private readonly store = new InMemoryStore();
  private readonly sync: WebSocketSyncedStore;
  private readonly state: PhoneAppViewState;
  private readonly unregisterProjection: () => void;
  private readonly log: Log;
  private synced = false;
  private closed = false;
  private seq = 0;

  constructor(channel: RTCDataChannel, state: PhoneAppViewState, log: Log) {
    this.state = state;
    this.log = log;
    this.unregisterProjection = registerProjection(this.store, (delta, store) =>
      projectPhoneDelta(this.state, delta, store),
    );
    this.sync = new WebSocketSyncedStore({
      role: "receiver",
      transport: dataChannelTransport(channel),
      onDisconnected: () => {
        if (this.closed) return;
        this.synced = false;
        phoneActions.setSynced(this.state, false);
        this.log("agent store disconnected");
      },
    });
    this.sync.setStore(this.store);

    this.store.addOnChangesCallback((delta, origin) => {
      if (origin !== this.sync.origin && this.synced) {
        this.sync.pushDelta(delta).catch((err) => this.log(`sync push failed: ${err}`));
      }
    });

    this.sync.initialize().then(
      () => {
        if (this.closed) return;
        const existingCmd = this.store.findOne({ id: PHONE_COMMAND_ID });
        if (existingCmd instanceof PhoneCommand) {
          this.seq = existingCmd.seq;
        }
        runInProjection(() => projectFullPhoneStore(this.state, this.store));
        this.synced = true;
        phoneActions.setSynced(this.state, true);
        this.log("agent store synced");
      },
      (err) => {
        if (!this.closed) this.log(`agent sync failed: ${err}`);
      },
    );
  }

  sendPrompt(sessionId: string, text: string): void {
    const trimmed = text.trim();
    if (!trimmed) return;
    this.seq += 1;
    phoneActions.writePhoneCommand(this.store, this.seq, sessionId, "prompt", trimmed);
  }

  cancelTurn(sessionId: string): void {
    this.seq += 1;
    phoneActions.writePhoneCommand(this.store, this.seq, sessionId, "cancel", "");
  }

  decidePermission(permissionId: string, decision: "approve" | "deny", note: string): void {
    phoneActions.writePermissionDecision(this.store, permissionId, decision, note);
  }

  close(): void {
    this.closed = true;
    this.synced = false;
    this.sync.dispose();
    this.unregisterProjection();
    phoneActions.setSynced(this.state, false);
    runInProjection(() => clearProjectedPhoneStore(this.state));
  }
}
