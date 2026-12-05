// Per-session sivkit trajectory store synced over an RTCDataChannel or WebSocket.
import type { ChatMessage } from "@misli/chat-ui";
import { makeObservable, observable, runInAction } from "mobx";
import { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import {
  dataChannelTransport,
  type SyncTransport,
  WebSocketSyncedStore,
  webSocketTransport,
} from "sivkit/storage/sync/WebSocketSyncedStore";
import { WS_AUTH_SUBPROTOCOL } from "./rpcClient";
import { type MediaRef, Message } from "./trajectory";
import {
  extractLatestAssistantText,
  normalizeTextAppendFrame,
  projectTrajectoryMessages,
} from "./trajectoryProjector";

type Log = (line: string) => void;

function withTextAppendSupport(
  inner: SyncTransport,
  store: InMemoryStore,
): SyncTransport {
  return {
    get isOpen() {
      return inner.isOpen;
    },
    get onOpen() {
      return inner.onOpen;
    },
    set onOpen(cb) {
      inner.onOpen = cb;
    },
    get onMessage() {
      return inner.onMessage;
    },
    set onMessage(cb) {
      inner.onMessage = cb ? (data) => cb(normalizeTextAppendFrame(data, store)) : null;
    },
    get onError() {
      return inner.onError;
    },
    set onError(cb) {
      inner.onError = cb;
    },
    get onClose() {
      return inner.onClose;
    },
    set onClose(cb) {
      inner.onClose = cb;
    },
    send(data: string) {
      inner.send(data);
    },
    close(code?: number, reason?: string) {
      inner.close(code, reason);
    },
  };
}

export class SessionChatLink {
  readonly sessionId: string;
  readonly store = new InMemoryStore();
  messages: ChatMessage[] = [];
  attachments: MediaRef[] = [];
  latestAssistantText = "";
  synced = false;
  error = "";

  private readonly sync: WebSocketSyncedStore;
  private readonly log: Log;
  private closed = false;

  constructor(
    sessionId: string,
    transport: SyncTransport,
    log: Log = () => {},
    onDisconnected?: () => void,
  ) {
    this.sessionId = sessionId;
    this.log = log;
    makeObservable(this, {
      messages: observable.ref,
      attachments: observable.ref,
      latestAssistantText: observable,
      synced: observable,
      error: observable,
    });

    this.sync = new WebSocketSyncedStore({
      role: "receiver",
      transport: withTextAppendSupport(transport, this.store),
      onDisconnected: () => {
        if (this.closed) return;
        runInAction(() => {
          this.synced = false;
        });
        this.log(`chat store ${sessionId} disconnected`);
        onDisconnected?.();
      },
    });
    this.sync.setStore(this.store);
    this.store.addOnChangesCallback(() => {
      if (!this.closed) this.reproject();
    });

    this.sync.initialize().then(
      () => {
        if (this.closed) return;
        this.reproject();
        runInAction(() => {
          this.synced = true;
          this.error = "";
        });
        this.log(`chat store ${sessionId} synced`);
      },
      (err) => {
        if (this.closed) return;
        runInAction(() => {
          this.error = String(err);
        });
        this.log(`chat store ${sessionId} sync failed: ${err}`);
        onDisconnected?.();
      },
    );
  }

  static fromDataChannel(
    sessionId: string,
    channel: RTCDataChannel,
    log?: Log,
    onDisconnected?: () => void,
  ): SessionChatLink {
    return new SessionChatLink(sessionId, dataChannelTransport(channel), log, onDisconnected);
  }

  static fromWebSocket(
    sessionId: string,
    url: string,
    apiToken: string,
    log?: Log,
    onDisconnected?: () => void,
  ): SessionChatLink {
    return new SessionChatLink(
      sessionId,
      webSocketTransport(url, [WS_AUTH_SUBPROTOCOL, apiToken]),
      log,
      onDisconnected,
    );
  }

  private reproject(): void {
    const projected = projectTrajectoryMessages(this.store);
    const latest = extractLatestAssistantText(this.store);
    const seen = new Set<string>();
    const imageRefs: MediaRef[] = [];
    for (const entity of this.store.find({})) {
      if (!(entity instanceof Message)) continue;
      for (const ref of entity.attachments) {
        if (!ref.path || !ref.mime.startsWith("image/") || seen.has(ref.path)) continue;
        seen.add(ref.path);
        imageRefs.push(ref);
      }
    }
    runInAction(() => {
      this.messages = projected;
      this.attachments = imageRefs;
      this.latestAssistantText = latest;
    });
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.sync.dispose();
    runInAction(() => {
      this.synced = false;
    });
  }
}
