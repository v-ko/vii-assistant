// Native Android audio player backed by ViiVoicePlugin's pre-decoded MediaPlayer queue + AudioTrack cues.
// Avoids WebView HTMLAudioElement grabbing permanent AUDIOFOCUS_GAIN (which pauses background music),
// pre-decodes/chains queued chunks natively so screen-locked transitions stay gapless,
// and falls back gracefully on older APKs without enqueueWav.

import {
  type AudioCueKind,
  enqueueWavNative,
  type ListenerHandle,
  type MusicMode,
  onWavEnded,
  onWavError,
  onWavStarted,
  playCueNative,
  playWavNative,
  setWavPlaybackRateNative,
  setWavStreamExpectingMoreNative,
  stopWavNative,
} from "./native";
import {
  type AudioPlayer,
  clampPlaybackRate,
  type EnqueueWavCallbacks,
  type EnqueueWavOptions,
} from "./voicePlayback";

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    parts.push(String.fromCharCode(...slice));
  }
  return btoa(parts.join(""));
}

interface NativeWavEntry {
  id: string;
  generation: number;
  callbacks: EnqueueWavCallbacks;
  started: boolean;
}

export class NativeAndroidAudioPlayer implements AudioPlayer {
  private readonly getMusicMode: () => MusicMode;
  private readonly getEarconsEnabled: () => boolean;
  private playbackRate = 1.0;
  private active = false;
  private activeId: string | null = null;
  private readonly entries = new Map<string, NativeWavEntry>();
  private generation = 0;
  private nextChunkSeq = 0;
  private accumulatedSourceMs = 0;
  private rateAnchorWallMs = 0;
  private disposed = false;
  private nativeQueueSupported = true;
  private legacyTail: Promise<void> = Promise.resolve();
  private startedHandle: ListenerHandle | undefined;
  private endedHandle: ListenerHandle | undefined;
  private errorHandle: ListenerHandle | undefined;

  constructor(getMusicMode: () => MusicMode, getEarconsEnabled: () => boolean = () => true) {
    this.getMusicMode = getMusicMode;
    this.getEarconsEnabled = getEarconsEnabled;
    this.startedHandle = onWavStarted(({ id, prepMs, gapMs, chained }) => {
      if (this.disposed) return;
      const entry = this.entries.get(id);
      if (!entry || entry.generation !== this.generation) return;
      this.active = true;
      this.activeId = id;
      this.accumulatedSourceMs = 0;
      this.rateAnchorWallMs = this.nowMs();
      if (!entry.started) {
        entry.started = true;
        entry.callbacks.onStarted?.({ prepMs, gapMs, chained });
      }
    });
    this.endedHandle = onWavEnded((id) => {
      if (this.disposed) return;
      const entry = this.entries.get(id);
      if (!entry || entry.generation !== this.generation) return;
      this.entries.delete(id);
      if (this.activeId === id) {
        this.active = false;
        this.activeId = null;
        this.accumulatedSourceMs = 0;
      }
      entry.callbacks.onEnded();
    });
    this.errorHandle = onWavError(({ id, error }) => {
      if (this.disposed) return;
      const entry = this.entries.get(id);
      if (!entry || entry.generation !== this.generation) return;
      this.entries.delete(id);
      if (this.activeId === id) {
        this.active = false;
        this.activeId = null;
        this.accumulatedSourceMs = 0;
      }
      if (entry.callbacks.onError) {
        entry.callbacks.onError(error);
      } else {
        entry.callbacks.onEnded();
      }
    });
  }

  private nowMs(): number {
    return typeof performance !== "undefined" ? performance.now() : Date.now();
  }

  setPlaybackRate(rate: number): void {
    const next = clampPlaybackRate(rate);
    if (this.active) {
      const now = this.nowMs();
      this.accumulatedSourceMs += Math.max(0, now - this.rateAnchorWallMs) * this.playbackRate;
      this.rateAnchorWallMs = now;
    }
    this.playbackRate = next;
    setWavPlaybackRateNative(next)?.catch(() => {});
  }

  setExpectingMore(expectMore: boolean): void {
    if (this.disposed || !this.nativeQueueSupported) return;
    setWavStreamExpectingMoreNative(expectMore)?.catch(() => {});
  }

  unlock(): void {
    // Native MediaPlayer / AudioTrack requires no browser autoplay gesture unlock.
  }

  async playWav(audioBytes: ArrayBuffer, onEnded: () => void): Promise<void> {
    if (this.disposed) return;
    const gen = ++this.generation;
    const id = `wav-${gen}-${++this.nextChunkSeq}`;
    this.entries.clear();
    this.active = false;
    this.activeId = id;
    this.accumulatedSourceMs = 0;
    const entry: NativeWavEntry = {
      id,
      generation: gen,
      callbacks: { onEnded },
      started: false,
    };
    this.entries.set(id, entry);

    const wavBase64 = arrayBufferToBase64(audioBytes);
    try {
      const res = await playWavNative(id, wavBase64, this.playbackRate, this.getMusicMode(), false);
      if (this.disposed || gen !== this.generation || res?.cancelled) {
        this.entries.delete(id);
        return;
      }
      if (!entry.started) {
        entry.started = true;
        this.active = true;
        this.activeId = id;
        this.rateAnchorWallMs = this.nowMs();
      }
    } catch (err) {
      if (gen === this.generation) {
        this.entries.delete(id);
        if (this.activeId === id) {
          this.active = false;
          this.activeId = null;
        }
      }
      throw err;
    }
  }

  async enqueueWav(
    audioBytes: ArrayBuffer,
    callbacks: EnqueueWavCallbacks,
    options?: EnqueueWavOptions,
  ): Promise<void> {
    if (this.disposed) return;
    const gen = this.generation;
    const expectMore = Boolean(options?.expectMore);

    if (!this.nativeQueueSupported) {
      await this.enqueueLegacySequential(audioBytes, callbacks, gen);
      return;
    }

    const id = `wav-${gen}-${++this.nextChunkSeq}`;
    const entry: NativeWavEntry = {
      id,
      generation: gen,
      callbacks,
      started: false,
    };
    this.entries.set(id, entry);

    const wavBase64 = arrayBufferToBase64(audioBytes);
    try {
      const res = await enqueueWavNative(
        id,
        wavBase64,
        this.playbackRate,
        this.getMusicMode(),
        expectMore,
      );
      if (this.disposed || gen !== this.generation || res?.cancelled) {
        this.entries.delete(id);
        return;
      }
      // If native started immediately and wavStarted wasn't emitted (older/bridged path), mark active.
      if (res?.started && !entry.started) {
        entry.started = true;
        this.active = true;
        this.activeId = id;
        this.accumulatedSourceMs = 0;
        this.rateAnchorWallMs = this.nowMs();
        callbacks.onStarted?.({ prepMs: res.prepMs, gapMs: 0, chained: false });
      }
    } catch (err: unknown) {
      this.entries.delete(id);
      const msg = String((err as { message?: unknown } | null)?.message ?? err);
      if (msg.includes("Unknown ViiVoice method")) {
        this.nativeQueueSupported = false;
        if (gen === this.generation && !this.disposed) {
          await this.enqueueLegacySequential(audioBytes, callbacks, gen);
        }
        return;
      }
      throw err;
    }
  }

  private async enqueueLegacySequential(
    audioBytes: ArrayBuffer,
    callbacks: EnqueueWavCallbacks,
    gen: number,
  ): Promise<void> {
    const run = async () => {
      if (this.disposed || gen !== this.generation) return;
      await new Promise<void>((resolve, reject) => {
        const id = `wav-${gen}-${++this.nextChunkSeq}`;
        const entry: NativeWavEntry = {
          id,
          generation: gen,
          callbacks: {
            onStarted: callbacks.onStarted,
            onEnded: () => {
              callbacks.onEnded();
              resolve();
            },
            onError: (err) => {
              callbacks.onError?.(err);
              resolve();
            },
          },
          started: false,
        };
        this.entries.set(id, entry);
        const wavBase64 = arrayBufferToBase64(audioBytes);
        playWavNative(id, wavBase64, this.playbackRate, this.getMusicMode(), false)?.then(
          (res) => {
            if (this.disposed || gen !== this.generation || res?.cancelled) {
              this.entries.delete(id);
              resolve();
              return;
            }
            entry.started = true;
            this.active = true;
            this.activeId = id;
            this.accumulatedSourceMs = 0;
            this.rateAnchorWallMs = this.nowMs();
            callbacks.onStarted?.({ prepMs: res?.prepMs, gapMs: 0, chained: false });
          },
          (err) => {
            this.entries.delete(id);
            reject(err);
          },
        );
      });
    };
    const next = this.legacyTail.then(run, run);
    this.legacyTail = next.catch(() => {});
    await next;
  }

  currentPositionMs(): number {
    if (!this.active) return 0;
    const elapsed = Math.max(0, this.nowMs() - this.rateAnchorWallMs) * this.playbackRate;
    return Math.max(0, Math.round(this.accumulatedSourceMs + elapsed));
  }

  stop(): number {
    const pos = this.currentPositionMs();
    this.generation++;
    const hadWork = this.active || this.activeId !== null || this.entries.size > 0;
    this.active = false;
    this.activeId = null;
    this.entries.clear();
    this.accumulatedSourceMs = 0;
    this.legacyTail = Promise.resolve();
    if (hadWork) {
      stopWavNative()?.catch(() => {});
    }
    return pos;
  }

  playClick(kind: "reply" | "other"): void {
    this.playCue(kind, false);
  }

  playCue(kind: AudioCueKind, haptic = true, sound?: boolean): void {
    if (this.disposed) return;
    const playSound = sound ?? this.getEarconsEnabled();
    if (!haptic && !playSound) return;
    playCueNative(kind, haptic, playSound)?.catch(() => {});
  }

  dispose(): void {
    this.disposed = true;
    this.stop();
    void this.startedHandle?.remove();
    void this.endedHandle?.remove();
    void this.errorHandle?.remove();
    this.startedHandle = undefined;
    this.endedHandle = undefined;
    this.errorHandle = undefined;
  }
}
