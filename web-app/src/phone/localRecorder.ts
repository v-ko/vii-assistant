// Parallel local phone-side audio capture tapping an already-acquired MediaStream.
// Uses MediaRecorder so Android never opens a second AudioRecord or disrupts Bluetooth A2DP.

export interface RecordedAudioClip {
  blob: Blob;
  mimeType: string;
  fileName: string;
  durationMs: number;
}

export interface MediaRecorderLike {
  readonly state: string;
  readonly mimeType: string;
  ondataavailable: ((event: { data: Blob }) => void) | null;
  onstop: (() => void) | null;
  onerror: ((event: unknown) => void) | null;
  start(timeslice?: number): void;
  stop(): void;
}

export interface MediaRecorderCtorLike {
  new (stream: MediaStream, options?: MediaRecorderOptions): MediaRecorderLike;
  isTypeSupported?: (mimeType: string) => boolean;
}

const PREFERRED_MIME_TYPES: ReadonlyArray<{ mime: string; ext: string }> = [
  { mime: "audio/webm;codecs=opus", ext: "webm" },
  { mime: "audio/webm", ext: "webm" },
  { mime: "audio/mp4;codecs=mp4a.40.2", ext: "m4a" },
  { mime: "audio/mp4", ext: "m4a" },
  { mime: "audio/ogg;codecs=opus", ext: "ogg" },
];

export function extensionForAudioMime(mimeType: string): string {
  const base = mimeType.split(";", 1)[0]?.trim().toLowerCase() ?? "";
  if (base === "audio/webm") return "webm";
  if (base === "audio/mp4" || base === "audio/x-m4a" || base === "audio/aac") return "m4a";
  if (base === "audio/ogg") return "ogg";
  if (base === "audio/wav" || base === "audio/x-wav" || base === "audio/wave") return "wav";
  return "webm";
}

export function pickSupportedAudioMime(
  recorderCtor?: MediaRecorderCtorLike | null,
): string | undefined {
  if (!recorderCtor || typeof recorderCtor.isTypeSupported !== "function") {
    return undefined;
  }
  for (const candidate of PREFERRED_MIME_TYPES) {
    try {
      if (recorderCtor.isTypeSupported(candidate.mime)) {
        return candidate.mime;
      }
    } catch {
      // Ignore browser quirks when probing codec strings.
    }
  }
  return undefined;
}

export interface LocalDictationRecorderOptions {
  timesliceMs?: number;
  recorderCtor?: MediaRecorderCtorLike | null;
  now?: () => number;
  onError?: (err: unknown) => void;
}

export class LocalDictationRecorder {
  private readonly timesliceMs: number;
  private readonly recorderCtor: MediaRecorderCtorLike | null;
  private readonly now: () => number;
  private readonly onError?: (err: unknown) => void;

  private recorder: MediaRecorderLike | null = null;
  private chunks: Blob[] = [];
  private mimeType = "";
  private startedAtMs = 0;
  private stopPromise: Promise<RecordedAudioClip | null> | null = null;

  constructor(options: LocalDictationRecorderOptions = {}) {
    this.timesliceMs = options.timesliceMs ?? 1000;
    this.recorderCtor =
      options.recorderCtor !== undefined
        ? options.recorderCtor
        : typeof MediaRecorder !== "undefined"
          ? (MediaRecorder as unknown as MediaRecorderCtorLike)
          : null;
    this.now = options.now ?? (() => Date.now());
    this.onError = options.onError;
  }

  get isSupported(): boolean {
    return this.recorderCtor !== null;
  }

  get isRecording(): boolean {
    return this.recorder !== null && this.recorder.state !== "inactive";
  }

  get durationMs(): number {
    if (!this.startedAtMs) return 0;
    return Math.max(0, this.now() - this.startedAtMs);
  }

  /** Start tapping an active MediaStream into 1-second local audio chunks. */
  start(stream: MediaStream): boolean {
    this.abort();
    if (!this.recorderCtor) return false;

    const chosenMime = pickSupportedAudioMime(this.recorderCtor);
    let rec: MediaRecorderLike;
    try {
      rec = chosenMime
        ? new this.recorderCtor(stream, { mimeType: chosenMime })
        : new this.recorderCtor(stream);
    } catch (err) {
      this.onError?.(err);
      return false;
    }

    this.chunks = [];
    this.mimeType = rec.mimeType || chosenMime || "audio/webm";
    this.startedAtMs = this.now();
    this.recorder = rec;
    this.stopPromise = null;

    rec.ondataavailable = (ev) => {
      if (this.recorder !== rec) return;
      if (ev.data && ev.data.size > 0) {
        this.chunks.push(ev.data);
      }
    };
    rec.onerror = (ev) => {
      if (this.recorder !== rec) return;
      this.onError?.(ev);
    };

    try {
      rec.start(this.timesliceMs);
    } catch (err) {
      this.recorder = null;
      this.chunks = [];
      this.startedAtMs = 0;
      this.onError?.(err);
      return false;
    }
    return true;
  }

  /** Stop recording, flush final chunk, and return the combined audio clip. */
  stop(): Promise<RecordedAudioClip | null> {
    if (this.stopPromise) return this.stopPromise;
    const rec = this.recorder;
    if (!rec) {
      const clip = this.buildClip();
      this.reset();
      return Promise.resolve(clip);
    }
    if (rec.state === "inactive") {
      const clip = this.buildClip();
      this.reset();
      return Promise.resolve(clip);
    }

    const promise = new Promise<RecordedAudioClip | null>((resolve) => {
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        const clip = this.buildClip();
        if (this.recorder === rec) {
          this.reset();
        }
        resolve(clip);
      };

      rec.onstop = finish;
      rec.onerror = (ev) => {
        this.onError?.(ev);
        finish();
      };
      try {
        rec.stop();
      } catch (err) {
        this.onError?.(err);
        finish();
      }
    });

    this.stopPromise = promise;
    return promise;
  }

  /** Immediately stop and discard buffered audio chunks. */
  abort(): void {
    const rec = this.recorder;
    this.reset();
    if (!rec) return;
    rec.ondataavailable = null;
    rec.onstop = null;
    rec.onerror = null;
    if (rec.state !== "inactive") {
      try {
        rec.stop();
      } catch {
        // Already stopped or stream ended.
      }
    }
  }

  private buildClip(): RecordedAudioClip | null {
    if (this.chunks.length === 0) return null;
    const mimeType =
      this.chunks.find((c) => c.type)?.type || this.mimeType || "audio/webm";
    const blob = new Blob(this.chunks, { type: mimeType });
    if (blob.size === 0) return null;
    const ext = extensionForAudioMime(mimeType);
    const durationMs = this.durationMs;
    return {
      blob,
      mimeType,
      fileName: `dictation.${ext}`,
      durationMs,
    };
  }

  private reset(): void {
    this.recorder = null;
    this.chunks = [];
    this.mimeType = "";
    this.startedAtMs = 0;
    this.stopPromise = null;
  }
}
