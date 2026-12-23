// Phone-side read-only sivkit roster store synchronized with vii over the agent-sync data channel.
import { registerProjection, runInProjection } from "sivkit/registries/Projection";
import { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import {
  dataChannelTransport,
  type SyncTransport,
  WebSocketSyncedStore,
} from "sivkit/storage/sync/WebSocketSyncedStore";
import { phoneActions } from "./actions";
import {
  clearProjectedPhoneStore,
  projectFullPhoneStore,
  projectPhoneDelta,
} from "./projector";
import type { PhoneAppViewState } from "./viewState";

type Log = (line: string) => void;

export class AgentControlLink {
  private readonly store = new InMemoryStore();
  private readonly transport: SyncTransport;
  private readonly sync: WebSocketSyncedStore;
  private readonly state: PhoneAppViewState;
  private readonly unregisterProjection: () => void;
  private readonly log: Log;
  private readonly onDisconnected?: () => void;
  private cleanupWait: (() => void) | null = null;
  private syncStarted = false;
  private notifiedDisconnect = false;
  private closed = false;

  constructor(
    channel: RTCDataChannel,
    state: PhoneAppViewState,
    log: Log,
    onDisconnected?: () => void,
  ) {
    this.state = state;
    this.log = log;
    this.onDisconnected = onDisconnected;
    this.unregisterProjection = registerProjection(this.store, (delta, store) =>
      projectPhoneDelta(this.state, delta, store),
    );
    this.transport = dataChannelTransport(channel);
    this.sync = new WebSocketSyncedStore({
      role: "receiver",
      transport: this.transport,
      onDisconnected: () => this.handleDisconnected("agent store disconnected"),
    });
    this.sync.setStore(this.store);

    // Wait for the DataChannel to actually open before starting WebSocketSyncedStore's 10s
    // handshake timer so WebRTC ICE/DTLS setup never eats into the sync timeout.
    if (channel.readyState === "open") {
      this.startSync();
    } else if (channel.readyState === "connecting") {
      const onOpen = () => {
        this.clearWait();
        this.startSync();
      };
      const onClose = () => {
        this.clearWait();
        this.handleDisconnected("agent store channel closed before opening");
      };
      channel.addEventListener("open", onOpen);
      channel.addEventListener("close", onClose);
      this.cleanupWait = () => {
        channel.removeEventListener("open", onOpen);
        channel.removeEventListener("close", onClose);
      };
    } else {
      queueMicrotask(() => this.handleDisconnected("agent store channel closed"));
    }
  }

  private clearWait(): void {
    this.cleanupWait?.();
    this.cleanupWait = null;
  }

  private handleDisconnected(reason: string): void {
    if (this.closed || this.notifiedDisconnect) return;
    this.notifiedDisconnect = true;
    phoneActions.setSynced(this.state, false);
    this.log(reason);
    this.onDisconnected?.();
  }

  private startSync(): void {
    if (this.closed) return;
    this.syncStarted = true;
    this.sync.initialize().then(
      () => {
        if (this.closed) return;
        runInProjection(() => projectFullPhoneStore(this.state, this.store));
        phoneActions.setSynced(this.state, true);
        this.log("agent store synced");
      },
      (err) => {
        this.handleDisconnected(`agent sync failed: ${err}`);
      },
    );
  }

  close(clearStore = true): void {
    this.closed = true;
    this.clearWait();
    this.sync.dispose();
    if (!this.syncStarted) this.transport.close();
    this.unregisterProjection();
    phoneActions.setSynced(this.state, false);
    if (clearStore) {
      runInProjection(() => clearProjectedPhoneStore(this.state));
    }
  }
}
