// Native Android audio player backed by ViiVoicePlugin's MediaPlayer + AudioTrack cues.
// Avoids WebView HTMLAudioElement grabbing permanent AUDIOFOCUS_GAIN (which pauses background music)
// and keeps audio cues + reply playback reliable with the screen off or locked.

import {
  type AudioCueKind,
  type ListenerHandle,
  type MusicMode,
  onWavEnded,
  onWavError,
  playCueNative,
  playWavNative,
  setWavPlaybackRateNative,
  stopWavNative,
} from "./native";
import { type AudioPlayer, clampPlaybackRate } from "./voicePlayback";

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

export class NativeAndroidAudioPlayer implements AudioPlayer {
  private readonly getMusicMode: () => MusicMode;
  private readonly getEarconsEnabled: () => boolean;
  private playbackRate = 1.0;
  private active = false;
  private activeId: string | null = null;
  private activeOnEnded: (() => void) | null = null;
  private generation = 0;
  private accumulatedSourceMs = 0;
  private rateAnchorWallMs = 0;
  private disposed = false;
  private endedHandle: ListenerHandle | undefined;
  private errorHandle: ListenerHandle | undefined;

  constructor(getMusicMode: () => MusicMode, getEarconsEnabled: () => boolean = () => true) {
    this.getMusicMode = getMusicMode;
    this.getEarconsEnabled = getEarconsEnabled;
    this.endedHandle = onWavEnded((id) => {
      if (this.disposed || !this.active || this.activeId !== id) return;
      const cb = this.activeOnEnded;
      this.active = false;
      this.activeId = null;
      this.activeOnEnded = null;
      this.accumulatedSourceMs = 0;
      cb?.();
    });
    this.errorHandle = onWavError(({ id }) => {
      if (this.disposed || !this.active || this.activeId !== id) return;
      const cb = this.activeOnEnded;
      this.active = false;
      this.activeId = null;
      this.activeOnEnded = null;
      this.accumulatedSourceMs = 0;
      cb?.();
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

  unlock(): void {
    // Native MediaPlayer / AudioTrack requires no browser autoplay gesture unlock.
  }

  async playWav(audioBytes: ArrayBuffer, onEnded: () => void): Promise<void> {
    if (this.disposed) return;
    const gen = ++this.generation;
    const id = `wav-${gen}`;
    this.active = false;
    this.activeId = id;
    this.activeOnEnded = onEnded;
    this.accumulatedSourceMs = 0;

    const wavBase64 = arrayBufferToBase64(audioBytes);
    const res = await playWavNative(id, wavBase64, this.playbackRate, this.getMusicMode());
    if (this.disposed || gen !== this.generation || res?.cancelled) {
      return;
    }
    this.active = true;
    this.rateAnchorWallMs = this.nowMs();
  }

  currentPositionMs(): number {
    if (!this.active) return 0;
    const elapsed = Math.max(0, this.nowMs() - this.rateAnchorWallMs) * this.playbackRate;
    return Math.max(0, Math.round(this.accumulatedSourceMs + elapsed));
  }

  stop(): number {
    const pos = this.currentPositionMs();
    this.generation++;
    const wasActive = this.active || this.activeId !== null;
    this.active = false;
    this.activeId = null;
    this.activeOnEnded = null;
    this.accumulatedSourceMs = 0;
    if (wasActive) {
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
    void this.endedHandle?.remove();
    void this.errorHandle?.remove();
    this.endedHandle = undefined;
    this.errorHandle = undefined;
  }
}
