import assert from "node:assert/strict";
import test from "node:test";
import {
  type AudioPlayer,
  computeHeardPosition,
  type EnqueueWavCallbacks,
  type EnqueueWavOptions,
  type InterruptionReport,
  VoicePlaybackController,
  type VoiceReplyLike,
} from "../web-app/src/phone/voicePlayback.ts";

class FakeAudioPlayer implements AudioPlayer {
  positionMs = 0;
  playbackRate = 1.0;
  playing = false;
  stoppedCount = 0;
  playCount = 0;
  clicks: string[] = [];
  private onEndedCb: (() => void) | null = null;

  setPlaybackRate(rate: number): void {
    this.playbackRate = rate;
  }

  async playWav(_audioBytes: ArrayBuffer, onEnded: () => void): Promise<void> {
    this.playing = true;
    this.playCount++;
    this.onEndedCb = onEnded;
  }

  finishNaturally(): void {
    if (!this.playing) return;
    this.playing = false;
    const cb = this.onEndedCb;
    this.onEndedCb = null;
    cb?.();
  }

  currentPositionMs(): number {
    return this.playing ? this.positionMs : 0;
  }

  stop(): number {
    const pos = this.currentPositionMs();
    if (this.playing) this.stoppedCount++;
    this.playing = false;
    this.onEndedCb = null;
    return pos;
  }

  playClick(kind: "reply" | "other"): void {
    this.clicks.push(kind);
  }

  unlock(): void {}

  dispose(): void {
    this.stop();
  }
}

function makeReply(overrides: Partial<VoiceReplyLike> = {}): VoiceReplyLike {
  return {
    id: "vreply:1",
    session_id: "t3:a",
    summary: "Auth tests pass.",
    speech: "First we check auth then we check tokens.",
    audio_path: "blobs/a.wav",
    duration_ms: 2000,
    wordTimings: [
      { word: "First", start_ms: 0, end_ms: 200 },
      { word: "we", start_ms: 200, end_ms: 350 },
      { word: "check", start_ms: 350, end_ms: 550 },
      { word: "auth", start_ms: 550, end_ms: 800 },
      { word: "then", start_ms: 900, end_ms: 1100 },
      { word: "we", start_ms: 1100, end_ms: 1250 },
      { word: "check", start_ms: 1250, end_ms: 1500 },
      { word: "tokens", start_ms: 1500, end_ms: 1950 },
    ],
    status: "ready",
    played: false,
    created_at: "2026-04-01T10:00:00Z",
    ...overrides,
  };
}

test("computeHeardPosition tracks completed word timings and falls back proportionally", () => {
  const reply = makeReply();
  // 1. Mid-word interrupt at 600ms (inside "auth" 550..800) only counts completed words ("First we check")
  const partial = computeHeardPosition(reply.speech, reply.wordTimings, 600, reply.duration_ms);
  assert.equal(partial.heardTail, "First we check");
  assert.equal(partial.heardCharOffset, 14);

  // 2. Interrupt at 820ms (past "auth" end_ms 800) includes "auth"
  const mid = computeHeardPosition(reply.speech, reply.wordTimings, 820, reply.duration_ms);
  assert.equal(mid.heardTail, "First we check auth");
  assert.equal(mid.heardCharOffset, 19);

  // 3. Repeated word ("check" end_ms 1500) advances cursor past second occurrence
  const later = computeHeardPosition(reply.speech, reply.wordTimings, 1520, reply.duration_ms);
  assert.equal(later.heardTail, "First we check auth then we check");
  assert.equal(later.heardCharOffset, 33);

  // 4. Fallback when word timings are missing uses duration ratio
  const fallback = computeHeardPosition("one two three four", [], 1000, 2000);
  assert.equal(fallback.heardTail, "one two");
  assert.ok(fallback.heardCharOffset > 0);
});

test("VoicePlaybackController handles live auto-play, queuing, barge-in interrupt, and clean session switching", async () => {
  const player = new FakeAudioPlayer();
  const stateTransitions: Array<[string | null, string | null]> = [];
  const markedPlayed: Array<[string, number | undefined]> = [];
  const interrupts: InterruptionReport[] = [];

  // Controllable blob fetch to also verify stale async fetch cancellation
  let resolveSlowBlob: ((buf: ArrayBuffer) => void) | null = null;
  const controller = new VoicePlaybackController({
    fetchBlob: async (path) => {
      if (path === "blobs/slow.wav") {
        return new Promise<ArrayBuffer>((resolve) => {
          resolveSlowBlob = resolve;
        });
      }
      return new ArrayBuffer(16);
    },
    player,
    onStateChange: (replyId, sessionId) => stateTransitions.push([replyId, sessionId]),
    onMarkPlayed: (replyId, offset) => markedPlayed.push([replyId, offset]),
    onInterrupted: (report) => interrupts.push(report),
  });

  // 1. Auto-plays unplayed replies in chronological order without dropping earlier unread clips
  const r1 = makeReply({ id: "vreply:1", session_id: "t3:a", created_at: "2026-04-01T10:00:00Z" });
  const r1b = makeReply({ id: "vreply:1b", session_id: "t3:a", created_at: "2026-04-01T10:00:05Z" });
  const rOther = makeReply({ id: "vreply:other", session_id: "t3:b" });
  controller.handleSyncedReplies([r1b, r1, rOther], "t3:a", true, false);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(controller.currentReplyId, "vreply:1");
  assert.equal(player.playing, true);

  // Completing r1 automatically advances to queued r1b
  player.finishNaturally();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(controller.currentReplyId, "vreply:1b");

  // 2. Barge-in interrupt computes heard tail and reports interruption
  player.positionMs = 820;
  const report = controller.interrupt({ report: true });
  assert.ok(report);
  assert.equal(report.heardTail, "First we check auth");
  assert.equal(interrupts.length, 1);
  assert.equal(controller.isPlaying, false);

  // 3. Switching away after playback started stops cleanly and reports interruption
  const r2 = makeReply({ id: "vreply:2", session_id: "t3:a", audio_path: "blobs/a.wav" });
  await controller.playReply(r2);
  player.positionMs = 400;
  controller.stopForSessionSwitch("t3:b");
  assert.equal(player.playing, false);
  assert.equal(controller.isPlaying, false);
  assert.equal(interrupts.length, 2);
  assert.equal(interrupts.at(-1)?.replyId, "vreply:2");

  // 4. Stale in-flight blob fetch is dropped without marking played if user switches sessions mid-fetch
  const playedCountBeforeSlow = markedPlayed.length;
  const slowReply = makeReply({ id: "vreply:slow", session_id: "t3:b", audio_path: "blobs/slow.wav" });
  const pendingPlay = controller.playReply(slowReply);
  controller.stopForSessionSwitch("t3:a");
  resolveSlowBlob?.(new ArrayBuffer(16));
  await pendingPlay;
  assert.equal(player.playing, false);
  assert.equal(controller.currentReplyId, null);
  assert.equal(markedPlayed.length, playedCountBeforeSlow);

  // 5. Natural completion marks played with full speech length
  const r3 = makeReply({ id: "vreply:3", session_id: "t3:a" });
  await controller.playReply(r3);
  player.finishNaturally();
  assert.equal(controller.isPlaying, false);
  assert.deepEqual(markedPlayed.at(-1), ["vreply:3", r3.speech.length]);
  assert.ok(stateTransitions.length >= 4);
});

test("VoicePlaybackController streams chunks incrementally, resumes after underrun, applies speed, and tracks cumulative barge-in offset", async () => {
  const player = new FakeAudioPlayer();
  const fetched: string[] = [];
  const markedPlayed: Array<[string, number | undefined]> = [];
  const interrupts: InterruptionReport[] = [];

  const controller = new VoicePlaybackController({
    fetchBlob: async (path) => {
      fetched.push(path);
      return new ArrayBuffer(16);
    },
    player,
    onStateChange: () => {},
    onMarkPlayed: (replyId, offset) => markedPlayed.push([replyId, offset]),
    onInterrupted: (report) => interrupts.push(report),
  });

  // 1. Speed setting propagates to player before and during playback
  controller.setPlaybackRate(1.35);
  assert.equal(player.playbackRate, 1.35);

  // 2. Reply arrives streaming with chunk 0 -> begins playing chunk 0 immediately
  const streamingChunk0 = makeReply({
    id: "vreply:stream1",
    status: "streaming",
    audio_path: "blobs/c0.wav",
    duration_ms: 850,
    chunks: [{ index: 0, audio_path: "blobs/c0.wav", duration_ms: 850, offset_ms: 0 }],
  });
  controller.handleSyncedReplies([streamingChunk0], "t3:a", true, false);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(controller.currentReplyId, "vreply:stream1");
  assert.deepEqual(fetched, ["blobs/c0.wav"]);
  assert.equal(player.playing, true);

  // 3. Chunk 0 finishes before chunk 1 arrives (underrun) -> waits without marking played
  player.finishNaturally();
  assert.equal(markedPlayed.length, 0);
  assert.equal(controller.currentReplyId, "vreply:stream1");

  // 4. Chunk 1 arrives + status transitions to ready -> resumes playback on chunk 1
  const streamingReady = makeReply({
    id: "vreply:stream1",
    status: "ready",
    audio_path: "blobs/full.wav",
    duration_ms: 2000,
    chunks: [
      { index: 0, audio_path: "blobs/c0.wav", duration_ms: 850, offset_ms: 0 },
      { index: 1, audio_path: "blobs/c1.wav", duration_ms: 1150, offset_ms: 850 },
    ],
  });
  controller.handleSyncedReplies([streamingReady], "t3:a", true, false);
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(fetched, ["blobs/c0.wav", "blobs/c1.wav"]);
  assert.equal(player.playing, true);

  // 5. Mid-chunk-1 barge-in adds chunk 1's offset_ms (850) + player.positionMs (700) = 1550ms
  player.positionMs = 700;
  const report = controller.interrupt({ report: true });
  assert.ok(report);
  assert.equal(report.positionMs, 1550);
  assert.equal(report.heardTail, "First we check auth then we check");
  assert.equal(interrupts.length, 1);
  assert.equal(controller.isPlaying, false);
});

class FakeQueuedNativePlayer implements AudioPlayer {
  positionMs = 0;
  playbackRate = 1.0;
  expectingMoreHistory: boolean[] = [];
  enqueuedCount = 0;
  stoppedCount = 0;
  private active: { callbacks: EnqueueWavCallbacks; chained: boolean } | null = null;
  private queue: Array<{ callbacks: EnqueueWavCallbacks }> = [];

  setPlaybackRate(rate: number): void {
    this.playbackRate = rate;
  }

  setExpectingMore(expectMore: boolean): void {
    this.expectingMoreHistory.push(expectMore);
  }

  async playWav(_audioBytes: ArrayBuffer, onEnded: () => void): Promise<void> {
    this.stop();
    this.active = { callbacks: { onEnded }, chained: false };
  }

  async enqueueWav(
    _audioBytes: ArrayBuffer,
    callbacks: EnqueueWavCallbacks,
    options?: EnqueueWavOptions,
  ): Promise<void> {
    this.enqueuedCount++;
    if (options?.expectMore !== undefined) {
      this.expectingMoreHistory.push(options.expectMore);
    }
    if (!this.active) {
      this.active = { callbacks, chained: false };
      callbacks.onStarted?.({ prepMs: 4, gapMs: 0, chained: false });
    } else {
      this.queue.push({ callbacks });
    }
  }

  get queuedDepth(): number {
    return this.queue.length;
  }

  get isActive(): boolean {
    return this.active !== null;
  }

  /** Simulates Android MediaPlayer.setNextMediaPlayer advancing natively without JS round-trip. */
  finishCurrentChunkNatively(): void {
    const cur = this.active;
    if (!cur) return;
    this.active = null;
    cur.callbacks.onEnded();
    const next = this.queue.shift();
    if (next) {
      this.active = { callbacks: next.callbacks, chained: true };
      next.callbacks.onStarted?.({ prepMs: 3, gapMs: 0, chained: true });
    }
  }

  currentPositionMs(): number {
    return this.active ? this.positionMs : 0;
  }

  stop(): number {
    const pos = this.currentPositionMs();
    if (this.active || this.queue.length > 0) this.stoppedCount++;
    this.active = null;
    this.queue.length = 0;
    return pos;
  }

  playClick(): void {}
  unlock(): void {}
  dispose(): void {
    this.stop();
  }
}

test("VoicePlaybackController eagerly double-buffers chunks into native queue for gapless screen-locked transitions", async () => {
  const player = new FakeQueuedNativePlayer();
  const markedPlayed: Array<[string, number | undefined]> = [];
  const interrupts: InterruptionReport[] = [];
  const diagnostics: string[] = [];

  const controller = new VoicePlaybackController({
    fetchBlob: async () => new ArrayBuffer(32),
    player,
    onStateChange: () => {},
    onMarkPlayed: (replyId, offset) => markedPlayed.push([replyId, offset]),
    onInterrupted: (report) => interrupts.push(report),
    onDiagnostic: (line) => diagnostics.push(line),
  });

  // 1. Reply starts streaming with chunk 0 -> immediately enqueued & playing natively.
  const s0 = makeReply({
    id: "vreply:q1",
    status: "streaming",
    audio_path: "blobs/q0.wav",
    duration_ms: 850,
    chunks: [{ index: 0, audio_path: "blobs/q0.wav", duration_ms: 850, offset_ms: 0 }],
  });
  controller.handleSyncedReplies([s0], "t3:a", true, false);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(player.enqueuedCount, 1);
  assert.equal(player.queuedDepth, 0);
  assert.equal(player.isActive, true);
  assert.equal(player.expectingMoreHistory.at(-1), true);

  // 2. Chunk 1 arrives WHILE chunk 0 is still playing -> eagerly enqueued natively ahead of boundary!
  const s1 = makeReply({
    id: "vreply:q1",
    status: "ready",
    audio_path: "blobs/qfull.wav",
    duration_ms: 2000,
    chunks: [
      { index: 0, audio_path: "blobs/q0.wav", duration_ms: 850, offset_ms: 0 },
      { index: 1, audio_path: "blobs/q1.wav", duration_ms: 1150, offset_ms: 850 },
    ],
  });
  controller.handleSyncedReplies([s1], "t3:a", true, false);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(player.enqueuedCount, 2);
  assert.equal(player.queuedDepth, 1);
  assert.equal(player.expectingMoreHistory.at(-1), false);

  // 3. Native MediaPlayer transitions from chunk 0 -> chunk 1 with 0ms gap.
  player.finishCurrentChunkNatively();
  assert.equal(player.isActive, true);
  assert.equal(player.queuedDepth, 0);
  assert.equal(markedPlayed.length, 0);
  assert.ok(diagnostics.some((d) => d.includes("chunk #1") && d.includes("chained=true")));

  // 4. Barge-in mid-chunk-1 still tracks exact cumulative word offset (850 + 700 = 1550ms).
  player.positionMs = 700;
  const report = controller.interrupt({ report: true });
  assert.ok(report);
  assert.equal(report.positionMs, 1550);
  assert.equal(report.heardTail, "First we check auth then we check");
  assert.equal(interrupts.length, 1);
  assert.equal(player.isActive, false);

  // 5. Full natural completion marks reply played only after the last chained chunk finishes.
  const s2 = makeReply({
    id: "vreply:q2",
    status: "ready",
    audio_path: "",
    duration_ms: 2000,
    chunks: [
      { index: 0, audio_path: "blobs/a0.wav", duration_ms: 850, offset_ms: 0 },
      { index: 1, audio_path: "blobs/a1.wav", duration_ms: 1150, offset_ms: 850 },
    ],
  });
  await controller.playReply(s2);
  assert.equal(player.enqueuedCount, 4);
  assert.equal(player.queuedDepth, 1);
  player.finishCurrentChunkNatively();
  assert.equal(markedPlayed.length, 0);
  player.finishCurrentChunkNatively();
  assert.deepEqual(markedPlayed.at(-1), ["vreply:q2", s2.speech.length]);
});
