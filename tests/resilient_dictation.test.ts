import assert from "node:assert/strict";
import test from "node:test";
import {
  LocalDictationRecorder,
  type MediaRecorderCtorLike,
  type MediaRecorderLike,
} from "../web-app/src/phone/localRecorder.ts";
import {
  InMemoryPendingDictationStorage,
  PendingDictationQueue,
  type PendingDictationRpcLike,
} from "../web-app/src/phone/pendingDictationStore.ts";

class FakeRpcError extends Error {
  readonly code: string;
  constructor(code: string, message: string) {
    super(message);
    this.name = "RpcError";
    this.code = code;
  }
}

class FakeMediaRecorder implements MediaRecorderLike {
  static supportedMimes = new Set<string>(["audio/webm;codecs=opus"]);
  static instances: FakeMediaRecorder[] = [];

  state = "inactive";
  mimeType: string;
  timeslice?: number;
  ondataavailable: ((event: { data: Blob }) => void) | null = null;
  onstop: (() => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;

  constructor(_stream: MediaStream, options?: MediaRecorderOptions) {
    this.mimeType = options?.mimeType ?? "audio/webm";
    FakeMediaRecorder.instances.push(this);
  }

  static isTypeSupported(mimeType: string): boolean {
    return FakeMediaRecorder.supportedMimes.has(mimeType);
  }

  start(timeslice?: number): void {
    this.timeslice = timeslice;
    this.state = "recording";
  }

  emitChunk(content: string): void {
    this.ondataavailable?.({ data: new Blob([content], { type: this.mimeType }) });
  }

  stop(): void {
    this.state = "inactive";
    this.ondataavailable?.({ data: new Blob(["tail"], { type: this.mimeType }) });
    this.onstop?.();
  }
}

test("LocalDictationRecorder picks supported MIME, collects chunks, and supports abort", async () => {
  FakeMediaRecorder.instances = [];
  FakeMediaRecorder.supportedMimes = new Set(["audio/mp4"]);
  let clock = 1000;
  const recorder = new LocalDictationRecorder({
    timesliceMs: 1000,
    recorderCtor: FakeMediaRecorder as unknown as MediaRecorderCtorLike,
    now: () => clock,
  });

  const dummyStream = {} as MediaStream;
  assert.equal(recorder.start(dummyStream), true);
  assert.equal(recorder.isRecording, true);

  const inst = FakeMediaRecorder.instances[0];
  assert.equal(inst.mimeType, "audio/mp4");
  assert.equal(inst.timeslice, 1000);

  inst.emitChunk("chunk-1-");
  clock += 3200;
  const clip = await recorder.stop();
  assert.ok(clip);
  assert.equal(clip.fileName, "dictation.m4a");
  assert.equal(clip.durationMs, 3200);
  assert.equal(await clip.blob.text(), "chunk-1-tail");
  assert.equal(recorder.isRecording, false);

  // Abort discards buffered chunks cleanly.
  assert.equal(recorder.start(dummyStream), true);
  FakeMediaRecorder.instances[1].emitChunk("discard-me");
  recorder.abort();
  assert.equal(recorder.isRecording, false);
  assert.equal(await recorder.stop(), null);
});

test("PendingDictationQueue drains FIFO, persists across reloads, and sweeps stale >24h clips", async () => {
  const storage = new InMemoryPendingDictationStorage();
  let clock = 10_000_000;

  // Seed one stale clip (>24h old) and one fresh clip.
  await storage.put({
    id: "stale-1",
    sessionId: "s1",
    mode: "send",
    blob: new Blob(["old"], { type: "audio/webm" }),
    mimeType: "audio/webm",
    fileName: "dictation.webm",
    durationMs: 2000,
    voice: true,
    interruptedTail: "",
    prefixText: "",
    createdAt: clock - 25 * 60 * 60 * 1000,
    retryCount: 0,
  });

  let ready = false;
  const uploads: string[] = [];
  const transcribed: Array<{ blobPath: string; clientId?: string }> = [];
  const sent: Array<{ sessionId: string; text: string; clientMessageId?: string; voice?: boolean }> =
    [];
  const drafts: Array<{ sessionId: string; text: string }> = [];

  const rpc: PendingDictationRpcLike = {
    async recoverDictation(dictationId) {
      return { dictation_id: dictationId, found: false, text: "", duration_ms: 0 };
    },
    async transcribeBlob(blobPath, clientId) {
      transcribed.push({ blobPath, clientId });
      return {
        text: blobPath.includes("1") ? "first clip" : "second clip",
        dictation_client_id: clientId,
        duration_ms: 2000,
      };
    },
    async sendPrompt(sessionId, text, _attachments, options) {
      sent.push({
        sessionId,
        text,
        clientMessageId: options?.clientMessageId,
        voice: options?.voice,
      });
      return { turn_id: `t-${sent.length}` };
    },
  };

  let uploadSeq = 0;
  const fileStore = {
    async addFile(_blob: Blob, name: string) {
      uploadSeq++;
      const path = `blobs/${uploadSeq}-${name}`;
      uploads.push(path);
      return { hash: `h-${uploadSeq}`, path };
    },
  };

  const queue = new PendingDictationQueue(storage, {
    getDeps: () => ({ ready, rpc: ready ? rpc : null, fileStore: ready ? fileStore : null }),
    onCommitDraft: (sessionId, text) => drafts.push({ sessionId, text }),
    now: () => clock,
  });

  await queue.init();
  // Stale clip swept on init.
  assert.equal(queue.summaries.length, 0);
  assert.equal((await storage.list()).length, 0);

  // Enqueue two clips while offline: one send with prefixText, one draft.
  clock += 1000;
  await queue.enqueue({
    id: "clip-1",
    sessionId: "s1",
    mode: "send",
    blob: new Blob(["audio-1"], { type: "audio/webm" }),
    mimeType: "audio/webm",
    fileName: "dictation.webm",
    durationMs: 3000,
    voice: true,
    interruptedTail: "earlier words",
    prefixText: "Existing draft",
    recordedPastDrop: true,
  });
  clock += 1000;
  await queue.enqueue({
    id: "clip-2",
    sessionId: "s1",
    mode: "draft",
    blob: new Blob(["audio-2"], { type: "audio/webm" }),
    mimeType: "audio/webm",
    fileName: "dictation.webm",
    durationMs: 2000,
    voice: false,
    interruptedTail: "",
    prefixText: "",
    recordedPastDrop: true,
  });
  assert.equal(queue.summaries.length, 2);

  // Simulate app reload: fresh queue instance backed by same IndexedDB/storage.
  queue.dispose();
  ready = true;
  const reloaded = new PendingDictationQueue(storage, {
    getDeps: () => ({ ready, rpc, fileStore }),
    onCommitDraft: (sessionId, text) => drafts.push({ sessionId, text }),
    now: () => clock,
  });
  await reloaded.init();
  assert.equal(reloaded.summaries.length, 2);
  await reloaded.drain();

  assert.equal(reloaded.summaries.length, 0);
  assert.equal((await storage.list()).length, 0);
  assert.deepEqual(uploads, ["blobs/1-dictation.webm", "blobs/2-dictation.webm"]);
  assert.deepEqual(transcribed, [
    { blobPath: "blobs/1-dictation.webm", clientId: "clip-1" },
    { blobPath: "blobs/2-dictation.webm", clientId: "clip-2" },
  ]);
  assert.deepEqual(sent, [
    {
      sessionId: "s1",
      text: "Existing draft first clip",
      clientMessageId: "clip-1",
      voice: true,
    },
  ]);
  assert.deepEqual(drafts, [{ sessionId: "s1", text: "second clip" }]);
  reloaded.dispose();
});

test("PendingDictationQueue uses Layer 2 recover fast path only when desktop has complete audio", async () => {
  const storage = new InMemoryPendingDictationStorage();
  let uploadCount = 0;
  const sent: string[] = [];

  const rpc: PendingDictationRpcLike = {
    async recoverDictation(dictationId) {
      if (dictationId === "d-complete") {
        return { dictation_id: dictationId, found: true, text: "recovered fast", duration_ms: 4800 };
      }
      // Desktop only received 2s out of a 6s local clip -> must fall back to full blob!
      return { dictation_id: dictationId, found: true, text: "truncated words", duration_ms: 2000 };
    },
    async transcribeBlob(_blobPath, clientId) {
      return { text: "full local transcript", dictation_client_id: clientId, duration_ms: 6000 };
    },
    async sendPrompt(_sessionId, text) {
      sent.push(text);
      return { turn_id: "t1" };
    },
  };
  const fileStore = {
    async addFile() {
      uploadCount++;
      return { hash: "h", path: "blobs/full.webm" };
    },
  };

  const queue = new PendingDictationQueue(storage, {
    getDeps: () => ({ ready: true, rpc, fileStore }),
    onCommitDraft: () => {},
  });

  // 1. Brief blip with complete desktop audio -> recovers without uploading blob.
  await queue.enqueue({
    id: "c-fast",
    sessionId: "s1",
    mode: "send",
    blob: new Blob(["local"], { type: "audio/webm" }),
    mimeType: "audio/webm",
    fileName: "dictation.webm",
    durationMs: 5000,
    voice: true,
    interruptedTail: "",
    prefixText: "",
    desktopDictationId: "d-complete",
    recordedPastDrop: false,
  });
  await queue.drain();
  assert.equal(uploadCount, 0);
  assert.deepEqual(sent, ["recovered fast"]);

  // 2. Desktop received noticeably less audio than local clip -> falls back to Layer 1 blob upload!
  await queue.enqueue({
    id: "c-full",
    sessionId: "s1",
    mode: "send",
    blob: new Blob(["full-local"], { type: "audio/webm" }),
    mimeType: "audio/webm",
    fileName: "dictation.webm",
    durationMs: 6000,
    voice: true,
    interruptedTail: "",
    prefixText: "",
    desktopDictationId: "d-partial",
    recordedPastDrop: false,
  });
  await queue.drain();
  assert.equal(uploadCount, 1);
  assert.deepEqual(sent, ["recovered fast", "full local transcript"]);
  queue.dispose();
});

test("PendingDictationQueue checkpoints upload & transcript across mid-drain drops without duplicating work", async () => {
  const storage = new InMemoryPendingDictationStorage();
  let uploadCalls = 0;
  let transcribeCalls = 0;
  let sendCalls = 0;
  let failSendOnce = true;
  let failTranscribeOnce = true;

  const rpc: PendingDictationRpcLike = {
    async recoverDictation(dictationId) {
      return { dictation_id: dictationId, found: false, text: "", duration_ms: 0 };
    },
    async transcribeBlob(_blobPath, clientId) {
      transcribeCalls++;
      if (failTranscribeOnce) {
        failTranscribeOnce = false;
        throw new FakeRpcError("disconnected", "RPC channel closed");
      }
      return { text: "zero loss text", dictation_client_id: clientId, duration_ms: 2000 };
    },
    async sendPrompt(_sessionId, _text) {
      sendCalls++;
      if (failSendOnce) {
        failSendOnce = false;
        throw new FakeRpcError("disconnected", "RPC channel closed");
      }
      return { turn_id: "t-ok" };
    },
  };
  const fileStore = {
    async addFile() {
      uploadCalls++;
      return { hash: "h", path: "blobs/clip.webm" };
    },
  };

  let ready = true;
  const queue = new PendingDictationQueue(storage, {
    getDeps: () => ({ ready, rpc, fileStore }),
    onCommitDraft: () => {},
  });

  await queue.init();
  ready = false;
  await queue.enqueue({
    id: "chk-1",
    sessionId: "s1",
    mode: "send",
    blob: new Blob(["bytes"], { type: "audio/webm" }),
    mimeType: "audio/webm",
    fileName: "dictation.webm",
    durationMs: 2000,
    voice: true,
    interruptedTail: "",
    prefixText: "",
    recordedPastDrop: true,
  });

  // Attempt 1: uploads blob, then transcribeBlob drops -> uploadedBlobPath is checkpointed!
  ready = true;
  await queue.drain();
  assert.equal(uploadCalls, 1);
  assert.equal(transcribeCalls, 1);
  assert.equal(sendCalls, 0);
  assert.equal(queue.summaries.length, 1);
  assert.equal(queue.summaries[0].retryCount, 0); // transport drop doesn't burn retries

  // Attempt 2: skips re-upload, transcribes, then sendPrompt drops -> transcribedText is checkpointed!
  await queue.drain();
  assert.equal(uploadCalls, 1);
  assert.equal(transcribeCalls, 2);
  assert.equal(sendCalls, 1);
  assert.equal(queue.summaries.length, 1);

  // Attempt 3: skips upload AND transcribe, retries sendPrompt only -> succeeds and deletes!
  await queue.drain();
  assert.equal(uploadCalls, 1);
  assert.equal(transcribeCalls, 2);
  assert.equal(sendCalls, 2);
  assert.equal(queue.summaries.length, 0);
  assert.equal((await storage.list()).length, 0);
  queue.dispose();
});
