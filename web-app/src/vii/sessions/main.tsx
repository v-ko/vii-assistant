import type { ChatImagePart, ChatMessage } from "@misli/chat-ui";
import {
  computed,
  makeObservable,
  observable,
  ObservableMap,
  ObservableSet,
  runInAction,
} from "mobx";
import { observer } from "mobx-react-lite";
import {
  type ClipboardEvent,
  type KeyboardEvent,
  StrictMode,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createRoot } from "react-dom/client";
import type { Delta } from "sivkit/model/Delta";
import { registerProjection, runInProjection } from "sivkit/registries/Projection";
import { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import { WebSocketSyncedStore, webSocketTransport } from "sivkit/storage/sync/WebSocketSyncedStore";
import { prepareImageForUpload } from "../../phone/images";
import "../../shared/chatStyles.css";
import { ChatTranscript } from "../../shared/ChatTranscript";
import {
  AGENT_SETTINGS_ID,
  AgentSession,
  AgentSessionVS,
  AgentSettings,
  AgentSettingsVS,
  PermissionRequest,
  PermissionRequestVS,
} from "../../shared/entities";
import { NewChatSheet } from "../../shared/NewChatSheet";
import { PermissionCard } from "../../shared/PermissionCard";
import {
  AgentRpcClient,
  type CreateSessionOptions,
  webSocketRpcTransport,
  WS_AUTH_SUBPROTOCOL,
} from "../../shared/rpcClient";
import { SessionChatLink } from "../../shared/SessionChatLink";
import { SessionRoster } from "../../shared/SessionRoster";
import type { MediaRef } from "../../shared/trajectory";
import { WsBlobClient } from "./wsBlobs";

declare global {
  interface Window {
    VII_SESSIONS_CONFIG?: {
      apiToken?: string;
    };
  }
}

interface PendingAttachment {
  id: string;
  name: string;
  previewUrl: string | null;
  mediaRef: MediaRef | null;
  uploading: boolean;
  error?: string;
}

function resolveApiToken(): string {
  const fromInjected = window.VII_SESSIONS_CONFIG?.apiToken;
  if (fromInjected) return fromInjected;
  return new URLSearchParams(location.search).get("token") ?? "";
}

function wsUrl(path: string): string {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${location.host}${path}`;
}

class DesktopSessionsViewState {
  readonly sessionsById: ObservableMap<string, AgentSessionVS> = observable.map();
  readonly permissionsById: ObservableMap<string, PermissionRequestVS> = observable.map();
  readonly decidedPermissionIds: ObservableSet<string> = observable.set();
  agentSettings: AgentSettingsVS | null = null;
  synced = false;
  rpcReady = false;
  rpcError = "";
  selectedSessionId: string | null = null;

  constructor() {
    makeObservable(this, {
      sessionsById: observable,
      permissionsById: observable,
      decidedPermissionIds: observable,
      agentSettings: observable.ref,
      synced: observable,
      rpcReady: observable,
      rpcError: observable,
      selectedSessionId: observable,
      selectedSession: computed,
      pendingPermissions: computed,
      selectedPermissions: computed,
      sessionsByWorkspace: computed,
    });
  }

  get selectedSession(): AgentSessionVS | null {
    return this.selectedSessionId ? (this.sessionsById.get(this.selectedSessionId) ?? null) : null;
  }

  get pendingPermissions(): PermissionRequestVS[] {
    return Array.from(this.permissionsById.values()).filter((p) => p.status === "pending");
  }

  get selectedPermissions(): PermissionRequestVS[] {
    if (!this.selectedSessionId) return [];
    return this.pendingPermissions.filter((p) => p.session_id === this.selectedSessionId);
  }

  get sessionsByWorkspace(): [string, AgentSessionVS[]][] {
    const folders = new Map<string, AgentSessionVS[]>();
    const sorted = Array.from(this.sessionsById.values()).sort((a, b) =>
      b.modified_at.localeCompare(a.modified_at),
    );
    for (const session of sorted) {
      const key = session.working_directory || "Other";
      folders.set(key, [...(folders.get(key) ?? []), session]);
    }
    return [...folders].sort(([a], [b]) => a.localeCompare(b));
  }
}

function projectRosterDelta(
  state: DesktopSessionsViewState,
  delta: Delta,
  store: InMemoryStore,
): void {
  for (const change of delta.changes()) {
    const id = change.entityId;
    if (change.isDelete()) {
      state.sessionsById.delete(id);
      state.permissionsById.delete(id);
      state.decidedPermissionIds.delete(id);
      if (id === AGENT_SETTINGS_ID) state.agentSettings = null;
      continue;
    }
    const entity = store.findOne({ id });
    if (entity instanceof AgentSession) {
      const existing = state.sessionsById.get(id);
      if (existing) existing.update(entity);
      else state.sessionsById.set(id, new AgentSessionVS(entity));
    } else if (entity instanceof PermissionRequest) {
      const existing = state.permissionsById.get(id);
      if (existing) existing.update(entity);
      else state.permissionsById.set(id, new PermissionRequestVS(entity));
    } else if (entity instanceof AgentSettings) {
      if (state.agentSettings) state.agentSettings.update(entity);
      else state.agentSettings = new AgentSettingsVS(entity);
    }
  }
}

function projectFullRoster(state: DesktopSessionsViewState, store: InMemoryStore): void {
  state.sessionsById.clear();
  state.permissionsById.clear();
  state.decidedPermissionIds.clear();
  state.agentSettings = null;
  for (const entity of store.find({})) {
    if (entity instanceof AgentSession) {
      state.sessionsById.set(entity.id, new AgentSessionVS(entity));
    } else if (entity instanceof PermissionRequest) {
      state.permissionsById.set(entity.id, new PermissionRequestVS(entity));
    } else if (entity instanceof AgentSettings) {
      state.agentSettings = new AgentSettingsVS(entity);
    }
  }
}

const appState = new DesktopSessionsViewState();

const DesktopApp = observer(function DesktopApp({
  state,
}: {
  state: DesktopSessionsViewState;
}) {
  const apiToken = useMemo(() => resolveApiToken(), []);
  const [showNewChat, setShowNewChat] = useState(false);
  const [creatingChat, setCreatingChat] = useState(false);
  const [createError, setCreateError] = useState("");
  const [activeChatLink, setActiveChatLink] = useState<SessionChatLink | null>(null);
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [pendingAttachments, setPendingAttachments] = useState<PendingAttachment[]>([]);
  const pendingAttachmentsRef = useRef<PendingAttachment[]>([]);
  pendingAttachmentsRef.current = pendingAttachments;

  const rpcRef = useRef<AgentRpcClient | null>(null);
  const blobClientRef = useRef<WsBlobClient | null>(null);
  const attachSeqRef = useRef(0);
  const imageCacheRef = useRef<Map<string, Promise<string | null>>>(new Map());
  const imageUrlsRef = useRef<string[]>([]);

  // Maintain a WebSocket blob client for pasting images, staging screenshots, and rendering images.
  useEffect(() => {
    if (!apiToken) return;
    const client = new WsBlobClient(wsUrl("/ws/blobs"), apiToken);
    blobClientRef.current = client;
    const cache = imageCacheRef.current;
    const urls = imageUrlsRef.current;
    return () => {
      client.close();
      if (blobClientRef.current === client) blobClientRef.current = null;
      cache.clear();
      for (const u of urls.splice(0, urls.length)) URL.revokeObjectURL(u);
    };
  }, [apiToken]);

  const clearPendingAttachments = useCallback(() => {
    for (const att of pendingAttachmentsRef.current) {
      if (att.previewUrl) URL.revokeObjectURL(att.previewUrl);
    }
    setPendingAttachments([]);
  }, []);

  const stageExternalAttachment = useCallback((mediaRef: MediaRef, name: string) => {
    const id = `att-${++attachSeqRef.current}`;
    setPendingAttachments((prev) => [
      ...prev,
      { id, name, previewUrl: null, mediaRef, uploading: false },
    ]);
    const blobs = blobClientRef.current;
    if (blobs && mediaRef.path) {
      blobs
        .fetchBlob(mediaRef.path)
        .then((blob) => {
          const url = URL.createObjectURL(blob);
          setPendingAttachments((prev) => {
            if (!prev.some((item) => item.id === id)) {
              URL.revokeObjectURL(url);
              return prev;
            }
            return prev.map((item) =>
              item.id === id ? { ...item, previewUrl: url } : item,
            );
          });
        })
        .catch(() => {
          // Thumbnail preview is optional; mediaRef is already stored on disk.
        });
    }
  }, []);

  // Connect roster store (/ws/agent-sync) and JSON-RPC (/ws/agent-rpc) with automatic retry.
  useEffect(() => {
    if (!apiToken) return;
    let disposed = false;
    let rosterTimer: ReturnType<typeof setTimeout> | undefined;
    let rpcTimer: ReturnType<typeof setTimeout> | undefined;
    let currentSync: WebSocketSyncedStore | null = null;
    let unregister: (() => void) | null = null;

    const connectRoster = () => {
      if (disposed) return;
      const store = new InMemoryStore();
      unregister?.();
      unregister = registerProjection(store, (delta, s) => projectRosterDelta(state, delta, s));
      const sync = new WebSocketSyncedStore({
        role: "receiver",
        transport: webSocketTransport(wsUrl("/ws/agent-sync"), [WS_AUTH_SUBPROTOCOL, apiToken]),
        onDisconnected: () => {
          if (disposed) return;
          runInAction(() => {
            state.synced = false;
          });
          rosterTimer = setTimeout(connectRoster, 1500);
        },
      });
      currentSync = sync;
      sync.setStore(store);
      sync.initialize().then(
        () => {
          if (disposed) return;
          runInProjection(() => projectFullRoster(state, store));
          runInAction(() => {
            state.synced = true;
            if (!state.selectedSessionId && state.sessionsById.size > 0) {
              const first = state.sessionsByWorkspace[0]?.[1]?.[0];
              if (first) state.selectedSessionId = first.id;
            }
          });
        },
        () => {
          if (!disposed) rosterTimer = setTimeout(connectRoster, 1500);
        },
      );
    };

    const connectRpc = () => {
      if (disposed) return;
      const transport = webSocketRpcTransport(wsUrl("/ws/agent-rpc"), apiToken);
      const client = new AgentRpcClient(transport, () => {
        if (disposed) return;
        if (rpcRef.current === client) {
          runInAction(() => {
            state.rpcReady = false;
          });
          rpcTimer = setTimeout(connectRpc, 1500);
        }
      });
      client.onEvent((event, params) => {
        if (event === "desktop.stage_attachment" && params.attachment) {
          const att = params.attachment as MediaRef;
          const name = typeof params.name === "string" && params.name ? params.name : "screenshot.png";
          stageExternalAttachment(att, name);
        }
      });
      transport.onOpen(() => {
        if (disposed || rpcRef.current !== client) return;
        runInAction(() => {
          state.rpcReady = true;
        });
      });
      rpcRef.current?.close();
      rpcRef.current = client;
    };

    connectRoster();
    connectRpc();

    return () => {
      disposed = true;
      clearTimeout(rosterTimer);
      clearTimeout(rpcTimer);
      currentSync?.dispose();
      unregister?.();
      rpcRef.current?.close();
      rpcRef.current = null;
      runInAction(() => {
        state.synced = false;
        state.rpcReady = false;
      });
    };
  }, [apiToken, state, stageExternalAttachment]);

  const selectedSession = state.selectedSession;
  const selectedSessionId = selectedSession?.id ?? null;
  const selectedHasHistory = selectedSession?.has_history ?? false;

  // Clear staged attachments when switching sessions.
  useEffect(() => {
    clearPendingAttachments();
  }, [selectedSessionId, clearPendingAttachments]);

  // Open an on-demand un-truncated trajectory store when a session is selected, retrying on drop.
  useEffect(() => {
    if (!apiToken || !selectedSessionId || !selectedHasHistory) {
      setActiveChatLink(null);
      return;
    }
    let disposed = false;
    let retryTimer: ReturnType<typeof setTimeout> | undefined;
    let currentLink: SessionChatLink | null = null;
    const url = wsUrl(`/ws/chat-sync/${encodeURIComponent(selectedSessionId)}?client=desktop`);

    const connectChat = () => {
      if (disposed) return;
      const link = SessionChatLink.fromWebSocket(
        selectedSessionId,
        url,
        apiToken,
        undefined,
        () => {
          if (disposed || currentLink !== link) return;
          retryTimer = setTimeout(connectChat, 1500);
        },
      );
      currentLink = link;
      setActiveChatLink(link);
    };

    connectChat();
    return () => {
      disposed = true;
      clearTimeout(retryTimer);
      currentLink?.close();
      setActiveChatLink((prev) => (prev === currentLink ? null : prev));
    };
  }, [apiToken, selectedSessionId, selectedHasHistory]);

  const resolveImageUrl = useCallback((part: ChatImagePart): Promise<string | null> => {
    const blobs = blobClientRef.current;
    if (!blobs) return Promise.resolve(null);
    const cached = imageCacheRef.current.get(part.src);
    if (cached) return cached;
    const pending = blobs
      .fetchBlob(part.src)
      .then((blob) => {
        if (part.mime?.startsWith("image/") && blob.type && !blob.type.startsWith("image/")) {
          imageCacheRef.current.delete(part.src);
          return null;
        }
        const url = URL.createObjectURL(blob);
        imageUrlsRef.current.push(url);
        return url;
      })
      .catch(() => {
        imageCacheRef.current.delete(part.src);
        return null;
      });
    imageCacheRef.current.set(part.src, pending);
    return pending;
  }, []);

  const isRunning =
    selectedSession?.status === "running" || selectedSession?.status === "inputNeeded";

  const transcriptMessages = useMemo<ChatMessage[]>(() => {
    if (!selectedSession) return [];
    if (
      activeChatLink &&
      activeChatLink.sessionId === selectedSession.id &&
      activeChatLink.messages.length > 0
    ) {
      return activeChatLink.messages;
    }
    if (!selectedSession.last_message) return [];
    return [
      {
        id: `last:${selectedSession.id}`,
        role: "assistant",
        parts: [{ type: "text", text: selectedSession.last_message }],
        status: isRunning ? "running" : "complete",
      },
    ];
  }, [activeChatLink, activeChatLink?.messages, selectedSession, isRunning]);

  const setRpcError = (msg: string) =>
    runInAction(() => {
      state.rpcError = msg;
    });

  const attachBlobs = async (files: Blob[], fallbackName: string) => {
    const blobs = blobClientRef.current;
    if (!blobs) {
      setRpcError("Blob channel not connected yet");
      return;
    }
    setRpcError("");
    for (const raw of files) {
      if (raw.type && !raw.type.startsWith("image/")) continue;
      const id = `att-${++attachSeqRef.current}`;
      const prepared = await prepareImageForUpload(raw, fallbackName);
      const previewUrl = URL.createObjectURL(prepared.blob);
      setPendingAttachments((prev) => [
        ...prev,
        { id, name: prepared.name, previewUrl, mediaRef: null, uploading: true },
      ]);
      try {
        const res = await blobs.uploadBlob(prepared.blob, prepared.name);
        const mediaRef: MediaRef = {
          hash: res.hash || null,
          path: res.path,
          mime: prepared.mime,
          width: prepared.width,
          height: prepared.height,
          byte_size: prepared.blob.size,
        };
        setPendingAttachments((prev) =>
          prev.map((item) =>
            item.id === id ? { ...item, mediaRef, uploading: false } : item,
          ),
        );
      } catch (err: any) {
        setPendingAttachments((prev) =>
          prev.map((item) =>
            item.id === id
              ? { ...item, uploading: false, error: String(err?.message || err) }
              : item,
          ),
        );
      }
    }
  };

  const removePendingAttachment = (id: string) => {
    setPendingAttachments((prev) => {
      const target = prev.find((a) => a.id === id);
      if (target?.previewUrl) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((a) => a.id !== id);
    });
  };

  const handlePaste = (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const items = Array.from(e.clipboardData?.items ?? []);
    const images: Blob[] = [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) images.push(file);
      }
    }
    if (images.length > 0) {
      e.preventDefault();
      void attachBlobs(images, "clipboard.png");
    }
  };

  const readyAttachments = pendingAttachments
    .filter((a): a is PendingAttachment & { mediaRef: MediaRef } => a.mediaRef !== null)
    .map((a) => a.mediaRef);
  const uploadingAttachments = pendingAttachments.some((a) => a.uploading);
  const canPrompt = Boolean(state.rpcReady && selectedSession?.can_prompt);
  const canCancel = Boolean(state.rpcReady && selectedSession?.can_cancel);

  const handleSend = async () => {
    if (!selectedSession || !canPrompt || sending || uploadingAttachments) return;
    const text = draft.trim();
    const attachments = readyAttachments;
    if (!text && attachments.length === 0) return;

    setRpcError("");
    setSending(true);
    setDraft("");
    try {
      await rpcRef.current?.sendPrompt(
        selectedSession.id,
        text,
        attachments.length > 0 ? attachments : undefined,
      );
      clearPendingAttachments();
    } catch (err: any) {
      setDraft(text);
      setRpcError(String(err?.message || err));
    } finally {
      setSending(false);
    }
  };

  const handleComposerKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void handleSend();
    }
  };

  const handleCancel = async () => {
    if (!selectedSession) return;
    setRpcError("");
    try {
      await rpcRef.current?.cancelTurn(selectedSession.id);
    } catch (err: any) {
      setRpcError(String(err?.message || err));
    }
  };

  const handleDecide = (
    permissionId: string,
    decision: "approve" | "deny",
    note: string,
  ) => {
    setRpcError("");
    runInAction(() => state.decidedPermissionIds.add(permissionId));
    rpcRef.current?.resolvePermission(permissionId, decision, note).catch((err) => {
      runInAction(() => state.decidedPermissionIds.delete(permissionId));
      setRpcError(String(err?.message || err));
    });
  };

  const handleCreateSession = async (opts: CreateSessionOptions) => {
    if (!rpcRef.current) return;
    setCreateError("");
    setCreatingChat(true);
    try {
      const res = await rpcRef.current.createSession(opts);
      setShowNewChat(false);
      if (res?.session_id) {
        runInAction(() => {
          state.selectedSessionId = res.session_id;
        });
      }
    } catch (err: any) {
      setCreateError(String(err?.message || err));
    } finally {
      setCreatingChat(false);
    }
  };

  if (!apiToken) {
    return (
      <main style={{ padding: 24 }}>
        <p className="muted">
          Missing Vii API token. Open this page from Vii or pass <code>?token=...</code>.
        </p>
      </main>
    );
  }

  return (
    <div className="desktop-shell">
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="brand">
            <span className={`dot ${state.synced ? "online" : "connecting"}`} />
            <span>Vii Sessions</span>
          </div>
          <div className="row" style={{ gap: 6 }}>
            {state.pendingPermissions.length > 0 && (
              <span className="pill inputNeeded">
                {state.pendingPermissions.length} pending
              </span>
            )}
            <button
              className="primary"
              style={{ padding: "4px 10px", fontSize: 12 }}
              disabled={!state.rpcReady}
              onClick={() => {
                setCreateError("");
                setShowNewChat((v) => !v);
              }}
            >
              {showNewChat ? "Close" : "+ New"}
            </button>
          </div>
        </div>

        {showNewChat && (
          <NewChatSheet
            settings={state.agentSettings}
            rpcReady={state.rpcReady}
            busy={creatingChat}
            error={createError}
            onCreate={handleCreateSession}
            onCancel={() => setShowNewChat(false)}
          />
        )}

        <div className="sidebar-scroll">
          <SessionRoster
            sessionsByWorkspace={state.sessionsByWorkspace}
            pendingPermissions={state.pendingPermissions}
            selectedSessionId={state.selectedSessionId}
            onSelect={(id) =>
              runInAction(() => {
                state.selectedSessionId = id;
                state.rpcError = "";
              })
            }
            emptyMessage={
              state.synced ? "No active agent sessions." : "Connecting to Vii…"
            }
          />
        </div>
      </aside>

      <section className="main-pane">
        {selectedSession ? (
          <>
            <header className="main-header">
              <div style={{ minWidth: 0 }}>
                <div className="main-title">
                  {selectedSession.title || "New session"}
                </div>
                <div className="muted">{selectedSession.working_directory}</div>
              </div>
              <div className="row">
                {selectedSession.provider && (
                  <span className="pill">{selectedSession.provider}</span>
                )}
                <span className={`pill ${selectedSession.status}`}>
                  {selectedSession.status}
                </span>
              </div>
            </header>

            {state.selectedPermissions.map((perm) => (
              <PermissionCard
                key={perm.id}
                permission={perm}
                sessionTitle={selectedSession.title || "Session"}
                decided={state.decidedPermissionIds.has(perm.id)}
                disabled={!state.rpcReady || !selectedSession.can_approve}
                onDecide={handleDecide}
              />
            ))}

            {state.rpcError && (
              <div className="muted" style={{ color: "var(--red)" }}>
                {state.rpcError}
              </div>
            )}

            <ChatTranscript
              key={selectedSession.id}
              messages={transcriptMessages}
              isRunning={isRunning}
              showComposer={false}
              resolveImageUrl={resolveImageUrl}
              emptyText={
                selectedSession.has_history && (!activeChatLink || !activeChatLink.synced)
                  ? "Loading trajectory…"
                  : "No messages yet."
              }
            />

            {pendingAttachments.length > 0 && (
              <div className="vii-staged-strip">
                {pendingAttachments.map((att) => (
                  <div key={att.id} className="vii-staged-chip">
                    {att.previewUrl && (
                      <img className="vii-staged-thumb" src={att.previewUrl} alt={att.name} />
                    )}
                    <div className="vii-staged-meta">
                      <span className="vii-staged-name">{att.name}</span>
                      {att.uploading && <span className="muted">Uploading…</span>}
                      {att.error && (
                        <span style={{ color: "var(--red)" }}>{att.error}</span>
                      )}
                    </div>
                    <button
                      type="button"
                      className="vii-staged-remove"
                      title="Remove attachment"
                      onClick={() => removePendingAttachment(att.id)}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div className="mchat-composer-wrap">
              <div className="mchat-composer">
                <textarea
                  className="mchat-composer-input"
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  onKeyDown={handleComposerKeyDown}
                  onPaste={handlePaste}
                  placeholder={
                    canPrompt
                      ? "Send a message or paste an image (Ctrl+V)…"
                      : "Session is read-only"
                  }
                  disabled={!canPrompt || sending}
                  rows={2}
                />
                <div className="mchat-composer-actions">
                  {isRunning && canCancel ? (
                    <button
                      type="button"
                      className="mchat-composer-btn mchat-composer-btn-stop"
                      onClick={() => void handleCancel()}
                    >
                      Stop
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="mchat-composer-btn mchat-composer-btn-send"
                      disabled={
                        !canPrompt ||
                        sending ||
                        uploadingAttachments ||
                        (!draft.trim() && readyAttachments.length === 0)
                      }
                      onClick={() => void handleSend()}
                    >
                      Send
                    </button>
                  )}
                </div>
              </div>
            </div>
          </>
        ) : (
          <div className="vii-empty muted">
            {state.synced ? "Select a session from the sidebar." : "Connecting to Vii…"}
          </div>
        )}
      </section>
    </div>
  );
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <DesktopApp state={appState} />
  </StrictMode>,
);
