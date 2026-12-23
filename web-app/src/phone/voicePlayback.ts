// App-level voice reply playback controller with pitch-preserving HTMLAudio playback,
// incremental chunk streaming, word-level interruption tracking, subtle reply chimes,
// and clean session switching.
import type { VoiceAudioChunk, VoiceWordTiming } from "../shared/entities";
import type { AudioCueKind } from "./native";

export type { AudioCueKind };

export interface VoiceReplyLike {
  id: string;
  session_id: string;
  summary: string;
  speech: string;
  audio_path: string;
  duration_ms: number;
  wordTimings: VoiceWordTiming[];
  chunks?: VoiceAudioChunk[];
  status: string;
  played: boolean;
  created_at: string;
}

export interface HeardPosition {
  heardTail: string;
  heardCharOffset: number;
}

export interface InterruptionReport {
  replyId: string;
  sessionId: string;
  positionMs: number;
  heardTail: string;
  heardCharOffset: number;
}

export interface QueuedWavMeta {
  prepMs?: number;
  gapMs?: number;
  chained?: boolean;
}

export interface EnqueueWavCallbacks {
  onStarted?: (meta?: QueuedWavMeta) => void;
  onEnded: () => void;
  onError?: (error: string) => void;
}

export interface EnqueueWavOptions {
  expectMore?: boolean;
}

export interface AudioPlayer {
  playWav(audioBytes: ArrayBuffer, onEnded: () => void): Promise<void>;
  enqueueWav?(
    audioBytes: ArrayBuffer,
    callbacks: EnqueueWavCallbacks,
    options?: EnqueueWavOptions,
  ): Promise<void>;
  setExpectingMore?(expectMore: boolean): void;
  setPlaybackRate?(rate: number): void;
  stop(): number;
  currentPositionMs(): number;
  playClick(kind: "reply" | "other"): void;
  playCue?(kind: AudioCueKind, haptic?: boolean, sound?: boolean): void;
  unlock(): void;
  dispose(): void;
}

const HEARD_TAIL_WORDS = 8;

export function clampPlaybackRate(rate: number): number {
  if (!Number.isFinite(rate)) return 1.0;
  return Math.min(2.0, Math.max(0.5, Math.round(rate * 100) / 100));
}

/** Compute the heard tail snippet and character offset for an interruption at `positionMs`. */
export function computeHeardPosition(
  speech: string,
  wordTimings: VoiceWordTiming[],
  positionMs: number,
  durationMs: number,
): HeardPosition {
  const pos = Math.max(0, positionMs);
  if (pos === 0 || !speech.trim()) {
    return { heardTail: "", heardCharOffset: 0 };
  }

  if (wordTimings.length > 0) {
    const heardWords: string[] = [];
    for (const timing of wordTimings) {
      if (timing.end_ms <= pos) {
        heardWords.push(timing.word);
      } else {
        break;
      }
    }
    if (heardWords.length === 0) {
      return { heardTail: "", heardCharOffset: 0 };
    }

    // Advance sequentially through `speech` to find the exact character offset even with repeated words.
    const lowerSpeech = speech.toLowerCase();
    let cursor = 0;
    for (const word of heardWords) {
      const idx = lowerSpeech.indexOf(word.toLowerCase(), cursor);
      if (idx !== -1) {
        cursor = idx + word.length;
      }
    }
    const tail = heardWords.slice(-HEARD_TAIL_WORDS).join(" ");
    return {
      heardTail: tail,
      heardCharOffset: cursor > 0 ? cursor : Math.min(speech.length, tail.length),
    };
  }

  if (durationMs > 0) {
    const ratio = Math.min(1, pos / durationMs);
    const allWords = speech.trim().split(/\s+/);
    const count = Math.max(1, Math.min(allWords.length, Math.round(allWords.length * ratio)));
    const heardWords = allWords.slice(0, count);
    const tail = heardWords.slice(-HEARD_TAIL_WORDS).join(" ");
    const approxOffset = Math.min(speech.length, Math.round(speech.length * ratio));
    return { heardTail: tail, heardCharOffset: approxOffset };
  }

  return { heardTail: "", heardCharOffset: 0 };
}

function applyPreservesPitch(audio: HTMLAudioElement): void {
  const el = audio as HTMLAudioElement & {
    preservesPitch?: boolean;
    webkitPreservesPitch?: boolean;
    mozPreservesPitch?: boolean;
  };
  el.preservesPitch = true;
  el.webkitPreservesPitch = true;
  el.mozPreservesPitch = true;
}

/**
 * Browser / Android WebView audio player.
 * Uses a single reusable `HTMLAudioElement` with `preservesPitch = true` so the
 * voice speed slider adjusts cadence without chipmunk pitch distortion and
 * `currentTime` stays aligned with source-audio word timings.
 */
export class WebAudioPlayer implements AudioPlayer {
  private readonly getEarconsEnabled: () => boolean;
  private ctx: AudioContext | null = null;
  private source: AudioBufferSourceNode | null = null;
  private audioEl: HTMLAudioElement | null = null;
  private activeObjectUrl: string | null = null;
  private playbackRate = 1.0;
  private startedAtSec = 0;
  private active = false;
  private generation = 0;
  private disposed = false;

  constructor(getEarconsEnabled: () => boolean = () => true) {
    this.getEarconsEnabled = getEarconsEnabled;
  }

  private ensureContext(): AudioContext | null {
    if (this.disposed || typeof window === "undefined") return null;
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return null;
    if (!this.ctx) {
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  private ensureAudioElement(): HTMLAudioElement | null {
    if (this.disposed || typeof Audio === "undefined") return null;
    if (!this.audioEl) {
      this.audioEl = new Audio();
      this.audioEl.preload = "auto";
      applyPreservesPitch(this.audioEl);
      this.audioEl.playbackRate = this.playbackRate;
    }
    return this.audioEl;
  }

  private revokeObjectUrl(): void {
    if (this.activeObjectUrl) {
      URL.revokeObjectURL(this.activeObjectUrl);
      this.activeObjectUrl = null;
    }
  }

  setPlaybackRate(rate: number): void {
    this.playbackRate = clampPlaybackRate(rate);
    if (this.audioEl) {
      applyPreservesPitch(this.audioEl);
      this.audioEl.playbackRate = this.playbackRate;
    }
    if (this.source) {
      this.source.playbackRate.value = this.playbackRate;
    }
  }

  unlock(): void {
    this.ensureContext();
    this.ensureAudioElement();
  }

  async playWav(audioBytes: ArrayBuffer, onEnded: () => void): Promise<void> {
    const audio = this.ensureAudioElement();
    if (audio && typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
      this.stop();
      const gen = ++this.generation;
      const blob = new Blob([audioBytes], { type: "audio/wav" });
      const url = URL.createObjectURL(blob);
      this.activeObjectUrl = url;
      applyPreservesPitch(audio);
      audio.src = url;
      audio.currentTime = 0;
      audio.playbackRate = this.playbackRate;
      this.active = true;
      audio.onended = () => {
        if (gen !== this.generation) return;
        this.active = false;
        audio.onended = null;
        this.revokeObjectUrl();
        onEnded();
      };
      try {
        await audio.play();
        if (this.disposed || gen !== this.generation) {
          audio.pause();
          return;
        }
        // Re-apply after play() because some WebView builds reset playbackRate on load.
        applyPreservesPitch(audio);
        audio.playbackRate = this.playbackRate;
        return;
      } catch (err) {
        if (gen !== this.generation) return;
        this.active = false;
        audio.onended = null;
        this.revokeObjectUrl();
        throw err;
      }
    }

    // Fallback to Web Audio API when HTMLAudioElement is unavailable.
    const ctx = this.ensureContext();
    if (!ctx) {
      throw new Error("Audio playback API unavailable");
    }
    this.stop();
    const gen = ++this.generation;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    if (this.disposed || gen !== this.generation || this.ctx !== ctx) return;
    const buffer = await ctx.decodeAudioData(audioBytes.slice(0));
    if (this.disposed || gen !== this.generation || this.ctx !== ctx) return;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.playbackRate.value = this.playbackRate;
    source.connect(ctx.destination);
    this.source = source;
    this.startedAtSec = ctx.currentTime;
    this.active = true;
    source.onended = () => {
      if (this.source !== source || gen !== this.generation) return;
      this.source = null;
      this.active = false;
      onEnded();
    };
    source.start(0);
  }

  currentPositionMs(): number {
    if (!this.active) return 0;
    if (this.audioEl && this.activeObjectUrl) {
      const t = this.audioEl.currentTime;
      return Number.isFinite(t) ? Math.max(0, Math.round(t * 1000)) : 0;
    }
    if (!this.ctx) return 0;
    return Math.max(
      0,
      Math.round((this.ctx.currentTime - this.startedAtSec) * this.playbackRate * 1000),
    );
  }

  stop(): number {
    this.generation++;
    const pos = this.currentPositionMs();
    this.active = false;
    if (this.audioEl) {
      this.audioEl.onended = null;
      try {
        this.audioEl.pause();
      } catch {
        // Already paused.
      }
      this.audioEl.removeAttribute("src");
      try {
        this.audioEl.load();
      } catch {
        // Ignore reset errors.
      }
    }
    this.revokeObjectUrl();
    const src = this.source;
    this.source = null;
    if (src) {
      src.onended = null;
      try {
        src.stop();
      } catch {
        // Already stopped.
      }
      try {
        src.disconnect();
      } catch {
        // Ignore disconnect errors.
      }
    }
    return pos;
  }

  playClick(kind: "reply" | "other"): void {
    this.playCue(kind, false);
  }

  playCue(kind: AudioCueKind, _haptic = true, sound?: boolean): void {
    const playSound = sound ?? this.getEarconsEnabled();
    if (!playSound) return;
    const ctx = this.ensureContext();
    if (!ctx || ctx.state !== "running") return;
    const playSeg = (
      startOffsetSec: number,
      startHz: number,
      endHz: number,
      durSec: number,
      peakGain: number,
    ) => {
      const t0 = ctx.currentTime + startOffsetSec;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(startHz, t0);
      if (endHz !== startHz) {
        osc.frequency.exponentialRampToValueAtTime(Math.max(20, endHz), t0 + durSec);
      }
      gain.gain.setValueAtTime(0.0001, t0);
      gain.gain.linearRampToValueAtTime(peakGain, t0 + Math.min(0.006, durSec / 3));
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + durSec);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t0);
      osc.stop(t0 + durSec + 0.005);
    };
    try {
      switch (kind) {
        case "record_start":
          playSeg(0, 520, 520, 0.042, 0.06);
          playSeg(0.042, 780, 780, 0.056, 0.07);
          break;
        case "record_pause":
          playSeg(0, 620, 620, 0.04, 0.055);
          playSeg(0.04, 460, 460, 0.052, 0.055);
          break;
        case "queued_offline":
          playSeg(0, 523, 523, 0.045, 0.055);
          playSeg(0.06, 659, 659, 0.06, 0.06);
          break;
        case "send":
          playSeg(0, 587, 587, 0.045, 0.06);
          playSeg(0.045, 880, 880, 0.075, 0.07);
          break;
        case "discard":
          playSeg(0, 380, 340, 0.058, 0.07);
          playSeg(0.086, 260, 220, 0.085, 0.07);
          break;
        case "interrupt":
          playSeg(0, 440, 390, 0.042, 0.05);
          break;
        case "reply":
          playSeg(0, 840, 620, 0.05, 0.06);
          break;
        case "other":
          playSeg(0, 520, 440, 0.045, 0.035);
          break;
        case "working_pulse":
          playSeg(0, 520, 540, 0.042, 0.028);
          break;
        case "connection_lost":
        case "error":
          playSeg(0, 520, 520, 0.058, 0.075);
          playSeg(0.08, 415, 415, 0.058, 0.075);
          playSeg(0.16, 310, 290, 0.095, 0.08);
          break;
        case "connection_restored":
          playSeg(0, 440, 440, 0.05, 0.055);
          playSeg(0.05, 660, 660, 0.075, 0.065);
          break;
      }
    } catch {
      // Non-critical tactile audio cue.
    }
  }

  dispose(): void {
    this.disposed = true;
    this.stop();
    this.audioEl = null;
    if (this.ctx) {
      this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}

export interface VoicePlaybackCallbacks {
  fetchBlob: (path: string) => Promise<ArrayBuffer>;
  player: AudioPlayer;
  onStateChange: (replyId: string | null, sessionId: string | null) => void;
  onMarkPlayed: (replyId: string, heardCharOffset?: number) => void;
  onInterrupted: (report: InterruptionReport) => void;
  onError?: (message: string) => void;
  onDiagnostic?: (line: string) => void;
}

/** Coordinates single-blob and chunk-streamed voice reply playback across sessions. */
export class VoicePlaybackController {
  private readonly callbacks: VoicePlaybackCallbacks;
  private activeReply: VoiceReplyLike | null = null;
  private playbackStarted = false;
  private playbackRate = 1.0;
  private generation = 0;
  private readonly autoPlayedIds = new Set<string>();
  // Chunk-streaming state for an in-flight `status === "streaming"` reply
  private streamingMode = false;
  private nativeQueueMode = false;
  private nextChunkPos = 0;
  private completedChunkCount = 0;
  private activeChunkOffsetMs = 0;
  private waitingForChunk = false;
  private pumpingNativeQueue = false;
  private pumpNativeQueueAgain = false;
  private lastChunkEndedAtMs = 0;
  private prefetchedChunks = new Map<string, Promise<ArrayBuffer>>();
  private chunkFetchMs = new Map<string, number>();
  private lastSyncContext: {
    replies: VoiceReplyLike[];
    activeSessionId: string | null;
    autoSpeak: boolean;
    isDictating: boolean;
  } | null = null;

  constructor(callbacks: VoicePlaybackCallbacks) {
    this.callbacks = callbacks;
  }

  private nowMs(): number {
    return typeof performance !== "undefined" ? performance.now() : Date.now();
  }

  get currentReplyId(): string | null {
    return this.activeReply?.id ?? null;
  }

  get currentSessionId(): string | null {
    return this.activeReply?.session_id ?? null;
  }

  get isPlaying(): boolean {
    return this.activeReply !== null;
  }

  setPlaybackRate(rate: number): void {
    this.playbackRate = clampPlaybackRate(rate);
    this.callbacks.player.setPlaybackRate?.(this.playbackRate);
  }

  unlock(): void {
    this.callbacks.player.unlock();
  }

  playReplyChime(kind: "reply" | "other" = "reply"): void {
    this.callbacks.player.playClick(kind);
  }

  playCue(kind: AudioCueKind, haptic = true, sound?: boolean): void {
    if (this.callbacks.player.playCue) {
      this.callbacks.player.playCue(kind, haptic, sound);
    } else if ((sound ?? true) && (kind === "reply" || kind === "other")) {
      this.callbacks.player.playClick(kind);
    }
  }

  private isPlayable(reply: VoiceReplyLike): boolean {
    if (reply.status === "ready") {
      return Boolean(reply.audio_path) || Boolean(reply.chunks && reply.chunks.length > 0);
    }
    if (reply.status === "streaming") {
      return Boolean(reply.chunks && reply.chunks.length > 0);
    }
    return false;
  }

  private prefetchChunk(path: string): Promise<ArrayBuffer> {
    const existing = this.prefetchedChunks.get(path);
    if (existing) return existing;
    const t0 = this.nowMs();
    const promise = this.callbacks.fetchBlob(path).then((buf) => {
      this.chunkFetchMs.set(path, Math.max(0, Math.round(this.nowMs() - t0)));
      return buf;
    });
    this.prefetchedChunks.set(path, promise);
    // Avoid unhandled rejection noise if the controller stops before awaiting this prefetch.
    promise.catch(() => {});
    return promise;
  }

  private clearStreamState(): void {
    this.streamingMode = false;
    this.nativeQueueMode = false;
    this.nextChunkPos = 0;
    this.completedChunkCount = 0;
    this.activeChunkOffsetMs = 0;
    this.waitingForChunk = false;
    this.pumpingNativeQueue = false;
    this.pumpNativeQueueAgain = false;
    this.lastChunkEndedAtMs = 0;
    this.prefetchedChunks.clear();
    this.chunkFetchMs.clear();
  }

  async playReply(reply: VoiceReplyLike): Promise<void> {
    if (!this.isPlayable(reply)) {
      this.callbacks.onError?.("Voice audio unavailable for this reply");
      return;
    }

    // Stop any currently playing reply quietly before starting the requested one.
    if (this.activeReply) {
      this.stopQuietly(false);
    }

    const gen = ++this.generation;
    this.activeReply = reply;
    this.playbackStarted = false;
    this.clearStreamState();
    this.callbacks.player.setPlaybackRate?.(this.playbackRate);
    this.callbacks.onStateChange(reply.id, reply.session_id);

    // Use incremental chunk playback while streaming (or if only chunks exist).
    const chunks = reply.chunks ?? [];
    if (reply.status === "streaming" || (!reply.audio_path && chunks.length > 0)) {
      this.streamingMode = true;
      this.nextChunkPos = 0;
      for (const ch of chunks) {
        this.prefetchChunk(ch.audio_path);
      }
      if (typeof this.callbacks.player.enqueueWav === "function") {
        this.nativeQueueMode = true;
        this.callbacks.player.setExpectingMore?.(reply.status === "streaming");
        await this.pumpNativeStreamQueue(gen);
      } else {
        await this.playNextStreamChunk(gen);
      }
      return;
    }

    // Single combined WAV path for already-completed replies (1 fetch, seamless replay).
    let audioBytes: ArrayBuffer;
    try {
      audioBytes = await this.callbacks.fetchBlob(reply.audio_path);
    } catch (err: unknown) {
      if (this.generation !== gen) return;
      this.activeReply = null;
      this.playbackStarted = false;
      this.callbacks.onStateChange(null, null);
      this.callbacks.onError?.(`Failed to load audio: ${String(err)}`);
      return;
    }

    if (this.generation !== gen) return;

    try {
      this.activeChunkOffsetMs = 0;
      await this.callbacks.player.playWav(audioBytes, () => {
        if (this.generation !== gen) return;
        this.finishActiveReply(reply);
      });
      if (this.generation === gen) {
        this.playbackStarted = true;
        this.autoPlayedIds.add(reply.id);
      }
    } catch (err: unknown) {
      if (this.generation !== gen) return;
      this.activeReply = null;
      this.playbackStarted = false;
      this.callbacks.onStateChange(null, null);
      this.callbacks.onError?.(`Audio playback failed: ${String(err)}`);
    }
  }

  private finishActiveReply(reply: VoiceReplyLike): void {
    this.autoPlayedIds.add(reply.id);
    this.activeReply = null;
    this.playbackStarted = false;
    this.clearStreamState();
    this.callbacks.onStateChange(null, null);
    this.callbacks.onMarkPlayed(reply.id, reply.speech.length);
    this.drainNextQueuedReply();
  }

  private async pumpNativeStreamQueue(gen: number): Promise<void> {
    const enqueueWav = this.callbacks.player.enqueueWav;
    if (!enqueueWav || this.generation !== gen || !this.activeReply || !this.nativeQueueMode) {
      return;
    }
    if (this.pumpingNativeQueue) {
      this.pumpNativeQueueAgain = true;
      return;
    }
    this.pumpingNativeQueue = true;
    try {
      while (this.generation === gen && this.activeReply && this.nativeQueueMode) {
        const reply = this.activeReply;
        const chunks = reply.chunks ?? [];
        if (this.nextChunkPos >= chunks.length) {
          this.callbacks.player.setExpectingMore?.(reply.status === "streaming");
          if (reply.status !== "streaming" && this.completedChunkCount >= chunks.length) {
            this.finishActiveReply(reply);
          }
          break;
        }

        const chunk = chunks[this.nextChunkPos];
        this.nextChunkPos++;

        // Prefetch any remaining chunks in parallel while pushing the current one natively.
        for (let i = this.nextChunkPos; i < chunks.length; i++) {
          this.prefetchChunk(chunks[i].audio_path);
        }

        let audioBytes: ArrayBuffer;
        try {
          audioBytes = await this.prefetchChunk(chunk.audio_path);
        } catch (err: unknown) {
          if (this.generation !== gen) return;
          this.callbacks.player.stop();
          this.activeReply = null;
          this.playbackStarted = false;
          this.clearStreamState();
          this.callbacks.onStateChange(null, null);
          this.callbacks.onError?.(`Failed to load audio chunk: ${String(err)}`);
          return;
        }

        if (this.generation !== gen || !this.activeReply) return;

        const latestReply = this.activeReply;
        const latestChunks = latestReply.chunks ?? [];
        const expectMore =
          latestReply.status === "streaming" || this.nextChunkPos < latestChunks.length;
        const fetchMs = this.chunkFetchMs.get(chunk.audio_path) ?? 0;

        try {
          await enqueueWav.call(
            this.callbacks.player,
            audioBytes,
            {
              onStarted: (meta) => {
                if (this.generation !== gen || !this.activeReply) return;
                this.activeChunkOffsetMs = chunk.offset_ms;
                this.playbackStarted = true;
                this.autoPlayedIds.add(this.activeReply.id);
                const jsGapMs =
                  this.lastChunkEndedAtMs > 0
                    ? Math.max(0, Math.round(this.nowMs() - this.lastChunkEndedAtMs))
                    : 0;
                const nativeGapMs = meta?.gapMs ?? jsGapMs;
                const prepMs = meta?.prepMs ?? 0;
                const chained = Boolean(meta?.chained);
                this.callbacks.onDiagnostic?.(
                  `tts chunk #${chunk.index}: fetch=${fetchMs}ms prep=${prepMs}ms gap=${nativeGapMs}ms chained=${chained}`,
                );
              },
              onEnded: () => {
                if (this.generation !== gen || !this.activeReply) return;
                this.lastChunkEndedAtMs = this.nowMs();
                this.activeChunkOffsetMs = chunk.offset_ms + chunk.duration_ms;
                this.completedChunkCount++;
                const cur = this.activeReply;
                const curChunks = cur.chunks ?? [];
                if (
                  cur.status !== "streaming" &&
                  this.completedChunkCount >= curChunks.length &&
                  this.nextChunkPos >= curChunks.length
                ) {
                  this.finishActiveReply(cur);
                }
              },
              onError: (errMsg) => {
                if (this.generation !== gen || !this.activeReply) return;
                this.callbacks.onDiagnostic?.(`tts chunk #${chunk.index} error: ${errMsg}`);
                this.lastChunkEndedAtMs = this.nowMs();
                this.activeChunkOffsetMs = chunk.offset_ms + chunk.duration_ms;
                this.completedChunkCount++;
                const cur = this.activeReply;
                const curChunks = cur.chunks ?? [];
                if (
                  cur.status !== "streaming" &&
                  this.completedChunkCount >= curChunks.length &&
                  this.nextChunkPos >= curChunks.length
                ) {
                  this.finishActiveReply(cur);
                }
              },
            },
            { expectMore },
          );
        } catch (err: unknown) {
          if (this.generation !== gen) return;
          this.callbacks.player.stop();
          this.activeReply = null;
          this.playbackStarted = false;
          this.clearStreamState();
          this.callbacks.onStateChange(null, null);
          this.callbacks.onError?.(`Audio playback failed: ${String(err)}`);
          return;
        }
      }
    } finally {
      this.pumpingNativeQueue = false;
      if (this.pumpNativeQueueAgain && this.generation === gen && this.activeReply) {
        this.pumpNativeQueueAgain = false;
        void this.pumpNativeStreamQueue(gen);
      }
    }
  }

  private async playNextStreamChunk(gen: number): Promise<void> {
    if (this.generation !== gen || !this.activeReply || !this.streamingMode) return;
    const reply = this.activeReply;
    const chunks = reply.chunks ?? [];

    if (this.nextChunkPos >= chunks.length) {
      if (reply.status === "streaming") {
        this.waitingForChunk = true;
        return;
      }
      this.finishActiveReply(reply);
      return;
    }

    const chunk = chunks[this.nextChunkPos];
    this.nextChunkPos++;
    this.waitingForChunk = false;

    // Prefetch upcoming chunks in parallel while the current chunk plays.
    for (let i = this.nextChunkPos; i < chunks.length; i++) {
      this.prefetchChunk(chunks[i].audio_path);
    }

    let audioBytes: ArrayBuffer;
    try {
      audioBytes = await this.prefetchChunk(chunk.audio_path);
    } catch (err: unknown) {
      if (this.generation !== gen) return;
      this.activeReply = null;
      this.playbackStarted = false;
      this.clearStreamState();
      this.callbacks.onStateChange(null, null);
      this.callbacks.onError?.(`Failed to load audio chunk: ${String(err)}`);
      return;
    }

    if (this.generation !== gen || !this.activeReply) return;

    try {
      const gapMs =
        this.lastChunkEndedAtMs > 0
          ? Math.max(0, Math.round(this.nowMs() - this.lastChunkEndedAtMs))
          : 0;
      const fetchMs = this.chunkFetchMs.get(chunk.audio_path) ?? 0;
      this.activeChunkOffsetMs = chunk.offset_ms;
      await this.callbacks.player.playWav(audioBytes, () => {
        if (this.generation !== gen) return;
        this.lastChunkEndedAtMs = this.nowMs();
        // Advance cumulative offset past the chunk that just ended in case we pause waiting.
        this.activeChunkOffsetMs = chunk.offset_ms + chunk.duration_ms;
        void this.playNextStreamChunk(gen);
      });
      if (this.generation === gen) {
        this.playbackStarted = true;
        this.autoPlayedIds.add(reply.id);
        this.callbacks.onDiagnostic?.(
          `tts chunk #${chunk.index}: fetch=${fetchMs}ms gap=${gapMs}ms chained=false`,
        );
      }
    } catch (err: unknown) {
      if (this.generation !== gen) return;
      this.activeReply = null;
      this.playbackStarted = false;
      this.clearStreamState();
      this.callbacks.onStateChange(null, null);
      this.callbacks.onError?.(`Audio playback failed: ${String(err)}`);
    }
  }

  /** Interrupt active playback (e.g. barge-in via Speak/Stop) and compute heard tail. */
  interrupt(options?: { report?: boolean }): InterruptionReport | null {
    const gen = ++this.generation;
    void gen;
    const active = this.activeReply;
    const hadStarted = this.playbackStarted;
    const baseOffsetMs = this.activeChunkOffsetMs;
    const chunkPosMs = this.callbacks.player.stop();
    const positionMs = baseOffsetMs + chunkPosMs;
    this.activeReply = null;
    this.playbackStarted = false;
    this.clearStreamState();
    this.callbacks.onStateChange(null, null);
    if (!active) return null;

    if (!hadStarted) {
      return {
        replyId: active.id,
        sessionId: active.session_id,
        positionMs: 0,
        heardTail: "",
        heardCharOffset: 0,
      };
    }

    const { heardTail, heardCharOffset } = computeHeardPosition(
      active.speech,
      active.wordTimings,
      positionMs,
      active.duration_ms,
    );
    const report: InterruptionReport = {
      replyId: active.id,
      sessionId: active.session_id,
      positionMs,
      heardTail,
      heardCharOffset,
    };
    if (options?.report !== false) {
      this.callbacks.onInterrupted(report);
    } else {
      this.callbacks.onMarkPlayed(active.id, heardCharOffset);
    }
    return report;
  }

  /** Stop playback cleanly when navigating to another session or back to the roster. */
  stopForSessionSwitch(nextSessionId: string | null): void {
    if (!this.activeReply) return;
    if (this.activeReply.session_id === nextSessionId) return;
    if (this.playbackStarted) {
      this.interrupt({ report: true });
    } else {
      this.stopQuietly(false);
    }
  }

  /** Auto-play unplayed ready/streaming replies in order and feed new chunks to an active stream. */
  handleSyncedReplies(
    replies: VoiceReplyLike[],
    activeSessionId: string | null,
    autoSpeak: boolean,
    isDictating: boolean,
  ): void {
    this.lastSyncContext = { replies, activeSessionId, autoSpeak, isDictating };

    // Keep an actively streaming reply updated with newly arrived chunks / completion status.
    if (this.activeReply && this.streamingMode) {
      const updated = replies.find((r) => r.id === this.activeReply!.id);
      if (updated) {
        this.activeReply = updated;
        const chunks = updated.chunks ?? [];
        for (let i = this.nextChunkPos; i < chunks.length; i++) {
          this.prefetchChunk(chunks[i].audio_path);
        }
        const gen = this.generation;
        if (this.nativeQueueMode) {
          this.callbacks.player.setExpectingMore?.(updated.status === "streaming");
          if (this.nextChunkPos < chunks.length) {
            void this.pumpNativeStreamQueue(gen);
          } else if (
            updated.status !== "streaming" &&
            this.completedChunkCount >= chunks.length
          ) {
            this.finishActiveReply(updated);
          }
        } else if (this.waitingForChunk) {
          if (this.nextChunkPos < chunks.length || updated.status !== "streaming") {
            void this.playNextStreamChunk(gen);
          }
        }
      }
      return;
    }

    if (!activeSessionId || !autoSpeak || isDictating) return;
    if (this.activeReply) return;
    const candidates = replies
      .filter(
        (r) =>
          r.session_id === activeSessionId &&
          !r.played &&
          this.isPlayable(r) &&
          !this.autoPlayedIds.has(r.id),
      )
      .sort((a, b) => a.created_at.localeCompare(b.created_at));
    if (candidates.length === 0) return;

    void this.playReply(candidates[0]);
  }

  private drainNextQueuedReply(): void {
    const ctx = this.lastSyncContext;
    if (!ctx) return;
    this.handleSyncedReplies(
      ctx.replies,
      ctx.activeSessionId,
      ctx.autoSpeak,
      ctx.isDictating,
    );
  }

  private stopQuietly(markPlayed: boolean): void {
    this.generation++;
    const active = this.activeReply;
    const hadStarted = this.playbackStarted;
    const baseOffsetMs = this.activeChunkOffsetMs;
    const positionMs = baseOffsetMs + this.callbacks.player.stop();
    this.activeReply = null;
    this.playbackStarted = false;
    this.clearStreamState();
    this.callbacks.onStateChange(null, null);
    if (active && markPlayed && hadStarted) {
      const { heardCharOffset } = computeHeardPosition(
        active.speech,
        active.wordTimings,
        positionMs,
        active.duration_ms,
      );
      this.callbacks.onMarkPlayed(active.id, heardCharOffset);
    }
  }

  dispose(): void {
    this.generation++;
    this.activeReply = null;
    this.clearStreamState();
    this.callbacks.player.dispose();
  }
}
