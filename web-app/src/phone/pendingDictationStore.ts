// Persistent IndexedDB Pending Voice Outbox + FIFO reconnect drain coordinator.
// Survives WebView reloads and backgrounding, deduplicates uploads/transcriptions/sends,
// and sweeps entries older than 24 hours.

import type { FileStoreAdapter } from "sivkit/storage/file-store/FileStoreAdapter";

function joinText(base: string, addition: string): string {
  const trimmedAddition = addition.trim();
  if (!trimmedAddition) return base;
  if (!base.trim()) return trimmedAddition;
  return /\s$/.test(base) ? `${base}${trimmedAddition}` : `${base} ${trimmedAddition}`;
}

function getErrorCode(err: unknown): string | undefined {
  if (err && typeof err === "object" && "code" in err) {
    const code = (err as { code?: unknown }).code;
    if (typeof code === "string") return code;
  }
  return undefined;
}

function makeDisconnectedError(message: string): Error & { code: string } {
  const err = new Error(message) as Error & { code: string };
  err.name = "RpcError";
  err.code = "disconnected";
  return err;
}

export const PENDING_DICTATION_DB = "vii-phone-dictation";
export const PENDING_DICTATION_STORE = "pending_clips";
export const STALE_CLIP_MAX_AGE_MS = 24 * 60 * 60 * 1000;
const BUSY_RETRY_DELAY_MS = 1500;
// Allow minor container/clock slack when comparing desktop-received PCM duration to local duration.
const RECOVER_DURATION_TOLERANCE_MS = 1500;

export type PendingDictationMode = "send" | "draft";

export interface PendingDictationClip {
  id: string;
  sessionId: string;
  mode: PendingDictationMode;
  /** Audio clip blob (may be omitted when retrying a text-only send after transcription succeeded). */
  blob: Blob | null;
  mimeType: string;
  fileName: string;
  durationMs: number;
  voice: boolean;
  interruptedTail: string;
  /** Existing draft text already in the composer when the user pressed Send offline. */
  prefixText: string;
  /** Desktop live dictation_id if streaming had started before the drop. */
  desktopDictationId?: string;
  /** True when the user kept speaking after connection dropped (must upload full local blob). */
  recordedPastDrop?: boolean;
  /** Cached desktop blob_path after BLOBS_CHANNEL upload so retries skip re-uploading. */
  uploadedBlobPath?: string;
  /** Cached Parakeet transcript so send_prompt retries skip re-transcribing. */
  transcribedText?: string;
  createdAt: number;
  retryCount: number;
  lastError?: string;
}

export interface PendingDictationSummary {
  id: string;
  sessionId: string;
  mode: PendingDictationMode;
  durationMs: number;
  createdAt: number;
  retryCount: number;
  lastError?: string;
  syncing: boolean;
}

export interface PendingDictationStorage {
  list(): Promise<PendingDictationClip[]>;
  put(clip: PendingDictationClip): Promise<void>;
  delete(id: string): Promise<void>;
  clear(): Promise<void>;
}

export class InMemoryPendingDictationStorage implements PendingDictationStorage {
  private readonly items = new Map<string, PendingDictationClip>();

  async list(): Promise<PendingDictationClip[]> {
    return Array.from(this.items.values()).sort((a, b) => a.createdAt - b.createdAt);
  }

  async put(clip: PendingDictationClip): Promise<void> {
    this.items.set(clip.id, { ...clip });
  }

  async delete(id: string): Promise<void> {
    this.items.delete(id);
  }

  async clear(): Promise<void> {
    this.items.clear();
  }
}

export class IndexedDbPendingDictationStorage implements PendingDictationStorage {
  private readonly dbName: string;
  private dbPromise: Promise<IDBDatabase> | null = null;

  constructor(dbName = PENDING_DICTATION_DB) {
    this.dbName = dbName;
  }

  private open(): Promise<IDBDatabase> {
    if (this.dbPromise) return this.dbPromise;
    this.dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
      const req = indexedDB.open(this.dbName, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(PENDING_DICTATION_STORE)) {
          db.createObjectStore(PENDING_DICTATION_STORE, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => {
        this.dbPromise = null;
        reject(req.error ?? new Error("Failed to open IndexedDB"));
      };
    });
    return this.dbPromise;
  }

  async list(): Promise<PendingDictationClip[]> {
    const db = await this.open();
    return new Promise<PendingDictationClip[]>((resolve, reject) => {
      const tx = db.transaction(PENDING_DICTATION_STORE, "readonly");
      const req = tx.objectStore(PENDING_DICTATION_STORE).getAll();
      req.onsuccess = () => {
        const rows = (req.result as PendingDictationClip[] | undefined) ?? [];
        rows.sort((a, b) => a.createdAt - b.createdAt);
        resolve(rows);
      };
      req.onerror = () => reject(req.error ?? new Error("IndexedDB list failed"));
    });
  }

  async put(clip: PendingDictationClip): Promise<void> {
    const db = await this.open();
    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction(PENDING_DICTATION_STORE, "readwrite");
      tx.objectStore(PENDING_DICTATION_STORE).put(clip);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB put failed"));
    });
  }

  async delete(id: string): Promise<void> {
    const db = await this.open();
    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction(PENDING_DICTATION_STORE, "readwrite");
      tx.objectStore(PENDING_DICTATION_STORE).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB delete failed"));
    });
  }

  async clear(): Promise<void> {
    const db = await this.open();
    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction(PENDING_DICTATION_STORE, "readwrite");
      tx.objectStore(PENDING_DICTATION_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB clear failed"));
    });
  }
}

export function createPendingDictationStorage(): PendingDictationStorage {
  if (typeof indexedDB !== "undefined") {
    return new IndexedDbPendingDictationStorage();
  }
  return new InMemoryPendingDictationStorage();
}

export function generateClientId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `clip-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function isTransportError(err: unknown): boolean {
  const code = getErrorCode(err);
  if (code === "disconnected" || code === "send_failed") {
    return true;
  }
  const msg = String((err as { message?: unknown } | null)?.message ?? err).toLowerCase();
  return (
    msg.includes("not connected") ||
    msg.includes("channel closed") ||
    msg.includes("channel not connected") ||
    msg.includes("disconnected") ||
    msg.includes("datachannel")
  );
}

export interface PendingDictationRpcLike {
  recoverDictation(
    dictationId: string,
  ): Promise<{ dictation_id: string; found: boolean; text: string; duration_ms: number }>;
  transcribeBlob(
    blobPath: string,
    dictationClientId?: string,
  ): Promise<{ text: string; dictation_client_id?: string; duration_ms: number }>;
  sendPrompt(
    sessionId: string,
    text: string,
    attachments?: undefined,
    options?: { voice?: boolean; interruptedTail?: string; clientMessageId?: string },
  ): Promise<{ turn_id: string }>;
}

export interface PendingDictationDrainCallbacks {
  getDeps: () => {
    ready: boolean;
    rpc: PendingDictationRpcLike | null;
    fileStore: Pick<FileStoreAdapter, "addFile"> | null;
  };
  onCommitDraft: (sessionId: string, text: string) => void;
  onSent?: (sessionId: string, text: string) => void;
  onQueueChanged?: (items: PendingDictationSummary[]) => void;
  onLog?: (line: string) => void;
  now?: () => number;
  staleMaxAgeMs?: number;
  busyRetryDelayMs?: number;
}

export class PendingDictationQueue {
  private readonly storage: PendingDictationStorage;
  private readonly callbacks: PendingDictationDrainCallbacks;
  private readonly now: () => number;
  private readonly staleMaxAgeMs: number;
  private readonly busyRetryDelayMs: number;

  private clips: PendingDictationClip[] = [];
  private activeId: string | null = null;
  private drainPromise: Promise<void> | null = null;
  private drainAgain = false;
  private initialized = false;
  private disposed = false;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(storage: PendingDictationStorage, callbacks: PendingDictationDrainCallbacks) {
    this.storage = storage;
    this.callbacks = callbacks;
    this.now = callbacks.now ?? (() => Date.now());
    this.staleMaxAgeMs = callbacks.staleMaxAgeMs ?? STALE_CLIP_MAX_AGE_MS;
    this.busyRetryDelayMs = callbacks.busyRetryDelayMs ?? BUSY_RETRY_DELAY_MS;
  }

  get summaries(): PendingDictationSummary[] {
    return this.clips.map((c) => ({
      id: c.id,
      sessionId: c.sessionId,
      mode: c.mode,
      durationMs: c.durationMs,
      createdAt: c.createdAt,
      retryCount: c.retryCount,
      lastError: c.lastError,
      syncing: this.activeId === c.id,
    }));
  }

  async init(): Promise<PendingDictationSummary[]> {
    if (this.initialized) return this.summaries;
    this.initialized = true;
    try {
      const loaded = await this.storage.list();
      const cutoff = this.now() - this.staleMaxAgeMs;
      const fresh: PendingDictationClip[] = [];
      for (const clip of loaded) {
        if (clip.createdAt < cutoff) {
          await this.storage.delete(clip.id).catch(() => {});
          this.callbacks.onLog?.(`swept stale offline voice clip ${clip.id}`);
        } else {
          fresh.push(clip);
        }
      }
      this.clips = fresh;
    } catch (err) {
      this.callbacks.onLog?.(`pending dictation load failed: ${err}`);
      this.clips = [];
    }
    this.emitChanged();
    return this.summaries;
  }

  async enqueue(
    input: Omit<PendingDictationClip, "id" | "createdAt" | "retryCount"> & { id?: string },
  ): Promise<PendingDictationClip> {
    if (!this.initialized) await this.init();
    const clip: PendingDictationClip = {
      ...input,
      id: input.id ?? generateClientId(),
      createdAt: this.now(),
      retryCount: 0,
    };
    await this.storage.put(clip);
    this.clips = [...this.clips.filter((c) => c.id !== clip.id), clip].sort(
      (a, b) => a.createdAt - b.createdAt,
    );
    this.emitChanged();
    this.callbacks.onLog?.(
      `queued offline voice clip (${clip.mode}, ${Math.round(clip.durationMs / 1000)}s)`,
    );
    void this.drain();
    return clip;
  }

  async discard(id: string): Promise<boolean> {
    const existed = this.clips.some((c) => c.id === id);
    this.clips = this.clips.filter((c) => c.id !== id);
    await this.storage.delete(id).catch(() => {});
    this.emitChanged();
    return existed;
  }

  async discardLatestForSession(sessionId: string): Promise<boolean> {
    for (let i = this.clips.length - 1; i >= 0; i--) {
      if (this.clips[i].sessionId === sessionId) {
        return this.discard(this.clips[i].id);
      }
    }
    return false;
  }

  async clearAll(): Promise<void> {
    this.clearRetryTimer();
    this.clips = [];
    await this.storage.clear().catch(() => {});
    this.emitChanged();
  }

  /** Clear errors on pending items (or a specific item) and trigger immediate drain. */
  async retry(id?: string): Promise<void> {
    this.clearRetryTimer();
    let changed = false;
    for (const clip of this.clips) {
      if (!id || clip.id === id) {
        if (clip.lastError) {
          clip.lastError = undefined;
          await this.storage.put(clip).catch(() => {});
          changed = true;
        }
      }
    }
    if (changed) this.emitChanged();
    await this.drain();
  }

  async drain(): Promise<void> {
    if (this.disposed) return;
    if (!this.initialized) await this.init();
    if (this.drainPromise) {
      this.drainAgain = true;
      await this.drainPromise;
      return;
    }
    const deps = this.callbacks.getDeps();
    if (!deps.ready || !deps.rpc) return;
    if (this.clips.length === 0) return;

    this.clearRetryTimer();
    const run = (async () => {
      try {
        while (!this.disposed) {
          const currentDeps = this.callbacks.getDeps();
          if (!currentDeps.ready || !currentDeps.rpc) break;
          // Pick oldest clip in FIFO order that is still in the queue.
          const next = this.clips[0];
          if (!next) break;
          // If this clip needs a blob upload and fileStore isn't ready yet, wait for BLOBS_CHANNEL.
          const needsBlobChannel =
            next.transcribedText === undefined &&
            next.blob !== null &&
            !next.uploadedBlobPath &&
            (Boolean(next.recordedPastDrop) || !next.desktopDictationId);
          if (needsBlobChannel && !currentDeps.fileStore) break;

          this.activeId = next.id;
          this.emitChanged();

          const outcome = await this.processOne(next, currentDeps.rpc, currentDeps.fileStore);
          this.activeId = null;
          this.emitChanged();

          if (outcome === "done") {
            continue;
          }
          if (outcome === "transport_lost") {
            // Wait quietly for reconnect; do not count as a failure.
            break;
          }
          if (outcome === "busy") {
            this.scheduleBusyRetry();
            break;
          }
          // Non-transport error: stop draining until user retries or next reconnect.
          break;
        }
      } finally {
        this.activeId = null;
        this.drainPromise = null;
        this.emitChanged();
        if (this.drainAgain && !this.disposed) {
          this.drainAgain = false;
          void this.drain();
        }
      }
    })();
    this.drainPromise = run;
    await run;
  }

  dispose(): void {
    this.disposed = true;
    this.clearRetryTimer();
  }

  private async processOne(
    clip: PendingDictationClip,
    rpc: PendingDictationRpcLike,
    fileStore: Pick<FileStoreAdapter, "addFile"> | null,
  ): Promise<"done" | "transport_lost" | "busy" | "error"> {
    try {
      let text = clip.transcribedText;

      // Layer 2 fast path: query desktop's blip recovery cache when user didn't speak past the drop.
      if (text === undefined && !clip.recordedPastDrop && clip.desktopDictationId) {
        try {
          const recovered = await rpc.recoverDictation(clip.desktopDictationId);
          const desktopComplete =
            clip.durationMs <= 0 ||
            recovered.duration_ms + RECOVER_DURATION_TOLERANCE_MS >= clip.durationMs;
          if (recovered.found && recovered.text.trim() && desktopComplete) {
            text = recovered.text.trim();
            clip.transcribedText = text;
            await this.persistIfPresent(clip);
            this.callbacks.onLog?.(`recovered dictation ${clip.desktopDictationId} from desktop cache`);
          }
        } catch (err) {
          if (isTransportError(err)) return "transport_lost";
          // Fall back to uploading the local audio blob on any recovery error.
        }
      }

      // Layer 1 path: upload local audio clip via BLOBS_CHANNEL and transcribe via Parakeet.
      if (text === undefined) {
        if (!clip.blob) {
          text = "";
        } else {
          text = await this.uploadAndTranscribe(clip, rpc, fileStore);
          clip.transcribedText = text;
          await this.persistIfPresent(clip);
        }
      }

      // Abort commit if the user discarded this clip while it was transcribing.
      if (!this.clips.some((c) => c.id === clip.id)) {
        return "done";
      }

      if (clip.mode === "draft") {
        if (text.trim()) {
          this.callbacks.onCommitDraft(clip.sessionId, text.trim());
        }
      } else {
        const fullText = joinText(clip.prefixText, text).trim();
        if (fullText) {
          await rpc.sendPrompt(clip.sessionId, fullText, undefined, {
            voice: clip.voice,
            interruptedTail: clip.interruptedTail || undefined,
            clientMessageId: clip.id,
          });
          this.callbacks.onSent?.(clip.sessionId, fullText);
        }
      }

      // Delete ONLY after the target operation succeeds.
      await this.discard(clip.id);
      return "done";
    } catch (err: unknown) {
      if (isTransportError(err)) {
        return "transport_lost";
      }
      const code = getErrorCode(err);
      if (code === "busy") {
        return "busy";
      }
      if (code === "no_audio" || code === "invalid_audio") {
        this.callbacks.onLog?.(
          `dropped unreadable offline voice clip ${clip.id}: ${String((err as { message?: unknown }).message || err)}`,
        );
        await this.discard(clip.id);
        return "done";
      }
      clip.retryCount += 1;
      clip.lastError = String((err as { message?: unknown } | null)?.message || err);
      await this.persistIfPresent(clip);
      this.callbacks.onLog?.(`offline voice clip sync failed (${clip.id}): ${clip.lastError}`);
      return "error";
    }
  }

  private async uploadAndTranscribe(
    clip: PendingDictationClip,
    rpc: PendingDictationRpcLike,
    fileStore: Pick<FileStoreAdapter, "addFile"> | null,
  ): Promise<string> {
    if (!clip.blob) return "";

    const uploadBlob = async (): Promise<string> => {
      if (!fileStore) throw makeDisconnectedError("Blob channel not connected yet");
      const uploaded = await fileStore.addFile(clip.blob!, clip.fileName);
      clip.uploadedBlobPath = uploaded.path;
      await this.persistIfPresent(clip);
      return uploaded.path;
    };

    let blobPath = clip.uploadedBlobPath || (await uploadBlob());
    try {
      const res = await rpc.transcribeBlob(blobPath, clip.id);
      return res.text.trim();
    } catch (err) {
      // If desktop restarted or pruned the cached blob before transcription, re-upload once.
      if (getErrorCode(err) === "not_found" && clip.uploadedBlobPath) {
        clip.uploadedBlobPath = undefined;
        await this.persistIfPresent(clip);
        blobPath = await uploadBlob();
        const res = await rpc.transcribeBlob(blobPath, clip.id);
        return res.text.trim();
      }
      throw err;
    }
  }

  private async persistIfPresent(clip: PendingDictationClip): Promise<void> {
    if (!this.clips.some((c) => c.id === clip.id)) return;
    await this.storage.put(clip).catch(() => {});
  }

  private scheduleBusyRetry(): void {
    this.clearRetryTimer();
    if (this.disposed) return;
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null;
      void this.drain();
    }, this.busyRetryDelayMs);
  }

  private clearRetryTimer(): void {
    if (this.retryTimer !== null) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
  }

  private emitChanged(): void {
    this.callbacks.onQueueChanged?.(this.summaries);
  }
}
