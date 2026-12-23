// Thin JSON-RPC client over an RTCDataChannel (phone) or local WebSocket (desktop).
import {
  createDataChannelTextDeframer,
  createDataChannelTextSender,
} from "sivkit/storage/sync/SyncTransport";
import type { MediaRef } from "./trajectory";

export const WS_AUTH_SUBPROTOCOL = "vii-token";

export class RpcError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.name = "RpcError";
    this.code = code;
  }
}

export interface RpcTransport {
  isOpen(): boolean;
  send(text: string): void;
  onOpen(cb: () => void): void;
  onMessage(cb: (text: string) => void): void;
  onClose(cb: () => void): void;
  close(): void;
}

export function dataChannelRpcTransport(channel: RTCDataChannel): RpcTransport {
  const sender = createDataChannelTextSender(channel);
  let messageCb: ((text: string) => void) | null = null;
  const close = () => {
    sender.dispose();
    deframer.clear();
    if (channel.readyState === "open" || channel.readyState === "connecting") {
      channel.close();
    }
  };
  const deframer = createDataChannelTextDeframer((text) => messageCb?.(text), {
    onError: () => close(),
  });
  channel.addEventListener("message", (event) => {
    deframer.push(typeof event.data === "string" ? event.data : String(event.data));
  });
  channel.addEventListener("close", () => {
    sender.dispose();
    deframer.clear();
  });
  return {
    isOpen: () => channel.readyState === "open",
    send: (text) => {
      try {
        sender.send(text);
      } catch (err) {
        close();
        throw err;
      }
    },
    onOpen: (cb) => channel.addEventListener("open", cb),
    onMessage: (cb) => {
      messageCb = cb;
    },
    onClose: (cb) => channel.addEventListener("close", cb),
    close,
  };
}

export function webSocketRpcTransport(url: string, apiToken: string): RpcTransport {
  const ws = new WebSocket(url, [WS_AUTH_SUBPROTOCOL, apiToken]);
  return {
    isOpen: () => ws.readyState === WebSocket.OPEN,
    send: (text) => ws.send(text),
    onOpen: (cb) => ws.addEventListener("open", cb),
    onMessage: (cb) =>
      ws.addEventListener("message", (event) => {
        cb(typeof event.data === "string" ? event.data : String(event.data));
      }),
    onClose: (cb) => ws.addEventListener("close", cb),
    close: () => {
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
    },
  };
}

type PendingCall = {
  resolve: (result: any) => void;
  reject: (error: Error) => void;
};

export interface CreateSessionOptions {
  workingDirectory: string;
  backend?: string;
  provider?: string;
  model?: string;
  effortOptionId?: string;
  effort?: string;
}

export interface AgentDefaultsUpdate {
  default_backend?: string;
  default_provider?: string;
  default_model?: string;
  default_effort_option_id?: string;
  default_effort?: string;
  default_workspace?: string;
}

export type RpcEventListener = (event: string, params: Record<string, unknown>) => void;

export class AgentRpcClient {
  private readonly transport: RpcTransport;
  private readonly pending = new Map<string, PendingCall>();
  private readonly queued: Array<{ id: string; frame: string }> = [];
  private readonly eventListeners = new Set<RpcEventListener>();
  private nextId = 0;
  private closed = false;

  constructor(transport: RpcTransport, onClosed?: () => void) {
    this.transport = transport;
    transport.onOpen(() => {
      if (this.closed) return;
      const toSend = this.queued.splice(0, this.queued.length);
      for (const item of toSend) {
        try {
          transport.send(item.frame);
        } catch (err) {
          this.closed = true;
          const failure = new RpcError("send_failed", String(err));
          this.rejectAll(failure);
          onClosed?.();
          return;
        }
      }
    });
    transport.onMessage((raw) => this.handleMessage(raw));
    transport.onClose(() => {
      if (this.closed) return;
      this.closed = true;
      this.queued.length = 0;
      this.rejectAll(new RpcError("disconnected", "RPC channel closed"));
      onClosed?.();
    });
  }

  get isOpen(): boolean {
    return !this.closed && this.transport.isOpen();
  }

  call<T = Record<string, unknown>>(
    method: string,
    params: Record<string, unknown> = {},
  ): Promise<T> {
    if (this.closed) {
      return Promise.reject(new RpcError("disconnected", "RPC client is closed"));
    }
    const id = `rpc-${++this.nextId}`;
    const frame = JSON.stringify({ id, method, params });
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      if (this.transport.isOpen()) {
        try {
          this.transport.send(frame);
        } catch (err) {
          this.pending.delete(id);
          reject(new RpcError("send_failed", String(err)));
        }
      } else {
        this.queued.push({ id, frame });
      }
    });
  }

  sendPrompt(
    sessionId: string,
    text: string,
    attachments?: MediaRef[],
    options?: { voice?: boolean; interruptedTail?: string; clientMessageId?: string },
  ): Promise<{ turn_id: string }> {
    const params: Record<string, unknown> = {
      session_id: sessionId,
      text: text.trim(),
    };
    if (attachments && attachments.length > 0) {
      params.attachments = attachments;
    }
    if (options?.voice) {
      params.voice = true;
    }
    if (options?.interruptedTail && options.interruptedTail.trim()) {
      params.interrupted_tail = options.interruptedTail.trim();
    }
    if (options?.clientMessageId && options.clientMessageId.trim()) {
      params.client_message_id = options.clientMessageId.trim();
    }
    return this.call<{ turn_id: string }>("send_prompt", params);
  }

  cancelTurn(sessionId: string): Promise<{ ok: boolean }> {
    return this.call<{ ok: boolean }>("cancel_turn", { session_id: sessionId });
  }

  resolvePermission(
    permissionId: string,
    decision: "approve" | "deny",
    note = "",
  ): Promise<{ ok: boolean }> {
    return this.call<{ ok: boolean }>("resolve_permission", {
      permission_id: permissionId,
      decision,
      note: note.trim(),
    });
  }

  createSession(
    workingDirectoryOrOpts: string | CreateSessionOptions,
    backend?: string,
  ): Promise<{ session_id: string }> {
    const opts: CreateSessionOptions =
      typeof workingDirectoryOrOpts === "string"
        ? { workingDirectory: workingDirectoryOrOpts, backend }
        : workingDirectoryOrOpts;
    const params: Record<string, unknown> = {
      working_directory: opts.workingDirectory,
    };
    if (opts.backend) params.backend = opts.backend;
    if (opts.provider) params.provider = opts.provider;
    if (opts.model) params.model = opts.model;
    if (opts.effortOptionId && opts.effort) {
      params.effort_option_id = opts.effortOptionId;
      params.effort = opts.effort;
    }
    return this.call<{ session_id: string }>("create_session", params);
  }

  setAgentDefaults(
    updates: AgentDefaultsUpdate,
  ): Promise<{ defaults: Record<string, string> }> {
    return this.call<{ defaults: Record<string, string> }>(
      "set_agent_defaults",
      updates as Record<string, unknown>,
    );
  }

  setSessionState(
    sessionId: string,
    action: "settle" | "unsettle" | "snooze" | "unsnooze" | "visit" | "mark_unread",
    snoozedUntil?: string,
  ): Promise<{ ok: boolean }> {
    const params: Record<string, unknown> = { session_id: sessionId, action };
    if (snoozedUntil) params.snoozed_until = snoozedUntil;
    return this.call<{ ok: boolean }>("set_session_state", params);
  }

  getDesktopChatState(): Promise<{ selected_session_id: string | null; popped_out: boolean }> {
    return this.call<{ selected_session_id: string | null; popped_out: boolean }>(
      "desktop.get_chat_state",
      {},
    );
  }

  selectDesktopSession(
    sessionId: string | null,
  ): Promise<{ selected_session_id: string | null; popped_out: boolean }> {
    return this.call<{ selected_session_id: string | null; popped_out: boolean }>(
      "desktop.select_session",
      { session_id: sessionId },
    );
  }

  setDesktopPoppedOut(
    poppedOut: boolean,
    sessionId?: string | null,
  ): Promise<{ selected_session_id: string | null; popped_out: boolean }> {
    const params: Record<string, unknown> = { popped_out: poppedOut };
    if (sessionId) params.session_id = sessionId;
    return this.call<{ selected_session_id: string | null; popped_out: boolean }>(
      "desktop.set_popped_out",
      params,
    );
  }

  openSessionExternal(sessionId: string): Promise<{ ok: boolean; url: string }> {
    return this.call<{ ok: boolean; url: string }>("desktop.open_session_external", {
      session_id: sessionId,
    });
  }

  startDictation(): Promise<{ dictation_id: string }> {
    return this.call<{ dictation_id: string }>("dictation.start", {});
  }

  finishDictation(dictationId: string): Promise<{ dictation_id: string; text: string }> {
    return this.call<{ dictation_id: string; text: string }>("dictation.finish", {
      dictation_id: dictationId,
    });
  }

  cancelDictation(dictationId?: string): Promise<{ ok: boolean }> {
    const params: Record<string, unknown> = {};
    if (dictationId) params.dictation_id = dictationId;
    return this.call<{ ok: boolean }>("dictation.cancel", params);
  }

  transcribeBlob(
    blobPath: string,
    dictationClientId?: string,
  ): Promise<{ text: string; dictation_client_id?: string; duration_ms: number }> {
    const params: Record<string, unknown> = { blob_path: blobPath };
    if (dictationClientId) params.dictation_client_id = dictationClientId;
    return this.call<{ text: string; dictation_client_id?: string; duration_ms: number }>(
      "dictation.transcribe_blob",
      params,
    );
  }

  recoverDictation(
    dictationId: string,
  ): Promise<{ dictation_id: string; found: boolean; text: string; duration_ms: number }> {
    return this.call<{
      dictation_id: string;
      found: boolean;
      text: string;
      duration_ms: number;
    }>("dictation.recover", {
      dictation_id: dictationId,
    });
  }

  registerPushToken(token: string): Promise<{ ok: boolean }> {
    return this.call<{ ok: boolean }>("phone.register_push_token", { token });
  }

  setActiveSession(
    sessionId: string | null,
    foreground = true,
  ): Promise<{ ok: boolean }> {
    return this.call<{ ok: boolean }>("phone.set_active_session", {
      session_id: sessionId,
      foreground,
    });
  }

  markVoiceReplyPlayed(
    replyId: string,
    heardCharOffset?: number,
  ): Promise<{ ok: boolean }> {
    const params: Record<string, unknown> = { reply_id: replyId };
    if (heardCharOffset !== undefined) params.heard_char_offset = heardCharOffset;
    return this.call<{ ok: boolean }>("voice.mark_played", params);
  }

  reportVoiceInterrupted(
    sessionId: string,
    replyId: string,
    positionMs: number,
    heardTail: string,
    heardCharOffset?: number,
  ): Promise<{ ok: boolean }> {
    const params: Record<string, unknown> = {
      session_id: sessionId,
      reply_id: replyId,
      position_ms: Math.max(0, Math.round(positionMs)),
      heard_tail: heardTail,
    };
    if (heardCharOffset !== undefined) params.heard_char_offset = heardCharOffset;
    return this.call<{ ok: boolean }>("voice.report_interrupted", params);
  }

  onEvent(listener: RpcEventListener): () => void {
    this.eventListeners.add(listener);
    return () => {
      this.eventListeners.delete(listener);
    };
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.queued.length = 0;
    this.eventListeners.clear();
    this.rejectAll(new RpcError("disconnected", "RPC client closed"));
    this.transport.close();
  }

  private handleMessage(raw: string): void {
    let parsed: {
      id?: string;
      event?: string;
      params?: Record<string, unknown>;
      result?: unknown;
      error?: { code?: string; message?: string };
    };
    try {
      parsed = JSON.parse(raw);
    } catch {
      return;
    }
    if (parsed.id == null && typeof parsed.event === "string") {
      const params =
        parsed.params && typeof parsed.params === "object" ? parsed.params : {};
      for (const listener of this.eventListeners) {
        listener(parsed.event, params);
      }
      return;
    }
    const id = parsed.id != null ? String(parsed.id) : "";
    const entry = this.pending.get(id);
    if (!entry) return;
    this.pending.delete(id);
    if (parsed.error) {
      entry.reject(
        new RpcError(
          parsed.error.code ?? "internal",
          parsed.error.message ?? "RPC error",
        ),
      );
    } else {
      entry.resolve(parsed.result);
    }
  }

  private rejectAll(err: Error): void {
    for (const entry of this.pending.values()) entry.reject(err);
    this.pending.clear();
  }
}
