// Phone-side read-only sivkit roster store synchronized with vii over the agent-sync data channel.
import { registerProjection, runInProjection } from "sivkit/registries/Projection";
import { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import { dataChannelTransport, WebSocketSyncedStore } from "sivkit/storage/sync/WebSocketSyncedStore";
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
  private readonly sync: WebSocketSyncedStore;
  private readonly state: PhoneAppViewState;
  private readonly unregisterProjection: () => void;
  private readonly log: Log;
  private closed = false;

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
        phoneActions.setSynced(this.state, false);
        this.log("agent store disconnected");
      },
    });
    this.sync.setStore(this.store);

    this.sync.initialize().then(
      () => {
        if (this.closed) return;
        runInProjection(() => projectFullPhoneStore(this.state, this.store));
        phoneActions.setSynced(this.state, true);
        this.log("agent store synced");
      },
      (err) => {
        if (!this.closed) this.log(`agent sync failed: ${err}`);
      },
    );
  }

  close(): void {
    this.closed = true;
    this.sync.dispose();
    this.unregisterProjection();
    phoneActions.setSynced(this.state, false);
    runInProjection(() => clearProjectedPhoneStore(this.state));
  }
}
