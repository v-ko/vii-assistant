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
  latestAssistantText = "";
  synced = false;
  error = "";

  private readonly transport: SyncTransport;
  private readonly sync: WebSocketSyncedStore;
  private readonly log: Log;
  private readonly onDisconnected?: () => void;
  private cleanupWait: (() => void) | null = null;
  private syncStarted = false;
  private notifiedDisconnect = false;
  private closed = false;

  constructor(
    sessionId: string,
    transport: SyncTransport,
    log: Log = () => {},
    onDisconnected?: () => void,
    waitChannel?: RTCDataChannel,
  ) {
    this.sessionId = sessionId;
    this.transport = transport;
    this.log = log;
    this.onDisconnected = onDisconnected;
    makeObservable(this, {
      messages: observable.ref,
      latestAssistantText: observable,
      synced: observable,
      error: observable,
    });

    this.sync = new WebSocketSyncedStore({
      role: "receiver",
      transport: withTextAppendSupport(transport, this.store),
      onDisconnected: () => this.handleDisconnected(`chat store ${sessionId} disconnected`),
    });
    this.sync.setStore(this.store);
    this.store.addOnChangesCallback(() => {
      if (!this.closed) this.reproject();
    });

    if (!waitChannel || waitChannel.readyState === "open") {
      this.startSync();
    } else if (waitChannel.readyState === "connecting") {
      const onOpen = () => {
        this.clearWait();
        this.startSync();
      };
      const onClose = () => {
        this.clearWait();
        this.handleDisconnected(`chat store ${sessionId} closed before opening`);
      };
      waitChannel.addEventListener("open", onOpen);
      waitChannel.addEventListener("close", onClose);
      this.cleanupWait = () => {
        waitChannel.removeEventListener("open", onOpen);
        waitChannel.removeEventListener("close", onClose);
      };
    } else {
      queueMicrotask(() => this.handleDisconnected(`chat store ${sessionId} closed`));
    }
  }

  private clearWait(): void {
    this.cleanupWait?.();
    this.cleanupWait = null;
  }

  private handleDisconnected(reason: string, errorText?: string): void {
    if (this.closed || this.notifiedDisconnect) return;
    this.notifiedDisconnect = true;
    runInAction(() => {
      this.synced = false;
      if (errorText !== undefined) this.error = errorText;
    });
    this.log(reason);
    this.onDisconnected?.();
  }

  private startSync(): void {
    if (this.closed) return;
    this.syncStarted = true;
    this.sync.initialize().then(
      () => {
        if (this.closed) return;
        this.reproject();
        runInAction(() => {
          this.synced = true;
          this.error = "";
        });
        this.log(`chat store ${this.sessionId} synced`);
      },
      (err) => {
        this.handleDisconnected(`chat store ${this.sessionId} sync failed: ${err}`, String(err));
      },
    );
  }

  static fromDataChannel(
    sessionId: string,
    channel: RTCDataChannel,
    log?: Log,
    onDisconnected?: () => void,
  ): SessionChatLink {
    return new SessionChatLink(sessionId, dataChannelTransport(channel), log, onDisconnected, channel);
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
    runInAction(() => {
      this.messages = projected;
      this.latestAssistantText = latest;
    });
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.clearWait();
    this.sync.dispose();
    if (!this.syncStarted) this.transport.close();
    runInAction(() => {
      this.synced = false;
    });
  }
}
