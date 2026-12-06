// App-level voice reply playback controller with Web Audio WAV playback,
// word-level interruption tracking, subtle reply chimes, and clean session switching.
import type { VoiceWordTiming } from "../shared/entities";

export interface VoiceReplyLike {
  id: string;
  session_id: string;
  summary: string;
  speech: string;
  audio_path: string;
  duration_ms: number;
  wordTimings: VoiceWordTiming[];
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

export interface AudioPlayer {
  playWav(audioBytes: ArrayBuffer, onEnded: () => void): Promise<void>;
  stop(): number;
  currentPositionMs(): number;
  playClick(kind: "reply" | "other"): void;
  unlock(): void;
  dispose(): void;
}

const HEARD_TAIL_WORDS = 8;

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

/** Browser / Android WebView audio player using Web Audio API. */
export class WebAudioPlayer implements AudioPlayer {
  private ctx: AudioContext | null = null;
  private source: AudioBufferSourceNode | null = null;
  private startedAtSec = 0;
  private active = false;
  private generation = 0;
  private disposed = false;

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

  unlock(): void {
    this.ensureContext();
  }

  async playWav(audioBytes: ArrayBuffer, onEnded: () => void): Promise<void> {
    const ctx = this.ensureContext();
    if (!ctx) {
      throw new Error("Web Audio API unavailable");
    }
    this.stop();
    const gen = ++this.generation;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    if (this.disposed || gen !== this.generation || this.ctx !== ctx) return;
    // Copy buffer because decodeAudioData detaches the supplied ArrayBuffer.
    const buffer = await ctx.decodeAudioData(audioBytes.slice(0));
    if (this.disposed || gen !== this.generation || this.ctx !== ctx) return;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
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
    if (!this.active || !this.ctx) return 0;
    return Math.max(0, Math.round((this.ctx.currentTime - this.startedAtSec) * 1000));
  }

  stop(): number {
    this.generation++;
    const pos = this.currentPositionMs();
    const src = this.source;
    this.source = null;
    this.active = false;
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
    const ctx = this.ensureContext();
    if (!ctx || ctx.state !== "running") return;
    try {
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      if (kind === "reply") {
        osc.frequency.setValueAtTime(840, now);
        osc.frequency.exponentialRampToValueAtTime(620, now + 0.04);
      } else {
        osc.frequency.setValueAtTime(520, now);
        osc.frequency.exponentialRampToValueAtTime(440, now + 0.04);
      }
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(kind === "reply" ? 0.06 : 0.035, now + 0.005);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.05);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.055);
    } catch {
      // Non-critical tactile audio cue.
    }
  }

  dispose(): void {
    this.disposed = true;
    this.stop();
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
}

/** Coordinates voice reply audio playback across sessions without leaking audio. */
export class VoicePlaybackController {
  private readonly callbacks: VoicePlaybackCallbacks;
  private activeReply: VoiceReplyLike | null = null;
  private playbackStarted = false;
  private generation = 0;
  private readonly autoPlayedIds = new Set<string>();
  private lastSyncContext: {
    replies: VoiceReplyLike[];
    activeSessionId: string | null;
    autoSpeak: boolean;
    isDictating: boolean;
  } | null = null;

  constructor(callbacks: VoicePlaybackCallbacks) {
    this.callbacks = callbacks;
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

  unlock(): void {
    this.callbacks.player.unlock();
  }

  playReplyChime(kind: "reply" | "other" = "reply"): void {
    this.callbacks.player.playClick(kind);
  }

  async playReply(reply: VoiceReplyLike): Promise<void> {
    if (!reply.audio_path || reply.status !== "ready") {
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
    this.callbacks.onStateChange(reply.id, reply.session_id);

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
      await this.callbacks.player.playWav(audioBytes, () => {
        if (this.generation !== gen) return;
        this.autoPlayedIds.add(reply.id);
        this.activeReply = null;
        this.playbackStarted = false;
        this.callbacks.onStateChange(null, null);
        this.callbacks.onMarkPlayed(reply.id, reply.speech.length);
        this.drainNextQueuedReply();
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

  /** Interrupt active playback (e.g. barge-in via Speak/Stop) and compute heard tail. */
  interrupt(options?: { report?: boolean }): InterruptionReport | null {
    this.generation++;
    const active = this.activeReply;
    const hadStarted = this.playbackStarted;
    const positionMs = this.callbacks.player.stop();
    this.activeReply = null;
    this.playbackStarted = false;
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

  /** Auto-play unplayed ready replies in order for the focused session without interrupting active audio. */
  handleSyncedReplies(
    replies: VoiceReplyLike[],
    activeSessionId: string | null,
    autoSpeak: boolean,
    isDictating: boolean,
  ): void {
    this.lastSyncContext = { replies, activeSessionId, autoSpeak, isDictating };
    if (!activeSessionId || !autoSpeak || isDictating) return;
    if (this.activeReply) return;
    const candidates = replies
      .filter(
        (r) =>
          r.session_id === activeSessionId &&
          !r.played &&
          r.status === "ready" &&
          Boolean(r.audio_path) &&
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
    const positionMs = this.callbacks.player.stop();
    this.activeReply = null;
    this.playbackStarted = false;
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
    this.callbacks.player.dispose();
  }
}
