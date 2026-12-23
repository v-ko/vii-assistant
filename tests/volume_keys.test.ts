import assert from "node:assert/strict";
import test from "node:test";
import { VolumeKeyController, type VolumeKeySnapshot } from "../web-app/src/phone/volumeKeys.ts";

function makeHarness(initial: Partial<VolumeKeySnapshot> = {}) {
  const state: VolumeKeySnapshot = {
    isPlayingReply: false,
    isListening: false,
    isBusy: false,
    hasDraft: false,
    ...initial,
  };
  const events: string[] = [];
  let nextTimerId = 1;
  const timers = new Map<number, () => void>();

  const controller = new VolumeKeyController({
    doubleClickMs: 380,
    getState: () => state,
    actions: {
      onStartRecording: () => {
        events.push("start");
        state.isListening = true;
      },
      onPauseRecording: () => {
        events.push("pause");
        state.isListening = false;
        state.hasDraft = true;
      },
      onSend: () => {
        events.push("send");
        state.isListening = false;
        state.hasDraft = false;
      },
      onDiscard: () => {
        events.push("discard");
        state.isListening = false;
        state.hasDraft = false;
      },
      onStopPlayback: () => {
        events.push("stopPlayback");
        state.isPlayingReply = false;
      },
      onBargeIn: () => {
        events.push("bargeIn");
        state.isPlayingReply = false;
        state.isListening = true;
      },
      onPassThrough: (key) => {
        events.push(`pass:${key}`);
      },
    },
    setTimer: (fn) => {
      const id = nextTimerId++;
      timers.set(id, fn);
      return id as unknown as ReturnType<typeof setTimeout>;
    },
    clearTimer: (id) => {
      timers.delete(id as unknown as number);
    },
  });

  const flushTimers = () => {
    const callbacks = Array.from(timers.values());
    timers.clear();
    for (const cb of callbacks) cb();
  };

  return { state, events, controller, flushTimers, pendingTimerCount: () => timers.size };
}

test("VolumeKeyController handles start, pause, resume, single-click send, and double-click discard", () => {
  const h = makeHarness();

  // 1. Idle -> Vol Up starts recording
  h.controller.handleKey("up");
  assert.deepEqual(h.events, ["start"]);
  assert.equal(h.state.isListening, true);

  // 2. Recording -> Vol Up pauses recording (keeps draft)
  h.controller.handleKey("up");
  assert.deepEqual(h.events, ["start", "pause"]);
  assert.equal(h.state.isListening, false);
  assert.equal(h.state.hasDraft, true);

  // 3. Paused with draft -> Vol Up resumes recording
  h.controller.handleKey("up");
  assert.deepEqual(h.events, ["start", "pause", "start"]);

  // 4. Recording -> Vol Down (1x) schedules send after double-click window
  h.controller.handleKey("down");
  assert.equal(h.pendingTimerCount(), 1);
  assert.deepEqual(h.events, ["start", "pause", "start"]);
  h.flushTimers();
  assert.deepEqual(h.events, ["start", "pause", "start", "send"]);
  assert.equal(h.state.isListening, false);
  assert.equal(h.state.hasDraft, false);

  // 5. Recording -> Vol Down (2x rapid) cancels pending send and discards draft
  h.controller.handleKey("up");
  h.controller.handleKey("down");
  assert.equal(h.pendingTimerCount(), 1);
  h.controller.handleKey("down");
  assert.equal(h.pendingTimerCount(), 0);
  assert.deepEqual(h.events.at(-1), "discard");
  assert.equal(h.state.isListening, false);
  assert.equal(h.state.hasDraft, false);
});

test("VolumeKeyController handles playback interrupt, barge-in, Vol-Up cancelling pending send, and busy guards", () => {
  const h = makeHarness({ isPlayingReply: true });

  // 1. Vii speaking -> Vol Down interrupts immediately with zero delay
  h.controller.handleKey("down");
  assert.deepEqual(h.events, ["stopPlayback"]);
  assert.equal(h.pendingTimerCount(), 0);

  // 2. Vii speaking -> Vol Up barges in (stop + start recording)
  h.state.isPlayingReply = true;
  h.controller.handleKey("up");
  assert.deepEqual(h.events, ["stopPlayback", "bargeIn"]);
  assert.equal(h.state.isListening, true);

  // 3. Vol Down followed immediately by Vol Up cancels pending send and pauses instead
  h.controller.handleKey("down");
  assert.equal(h.pendingTimerCount(), 1);
  h.controller.handleKey("up");
  assert.equal(h.pendingTimerCount(), 0);
  h.flushTimers();
  assert.deepEqual(h.events, ["stopPlayback", "bargeIn", "pause"]);

  // 4. Busy state suppresses duplicate starts/sends
  h.state.isBusy = true;
  h.controller.handleKey("up");
  h.controller.handleKey("down");
  h.flushTimers();
  assert.deepEqual(h.events, ["stopPlayback", "bargeIn", "pause"]);

  // 5. Idle Vol Down with no draft and no reply playing passes through to media volume
  h.state.isBusy = false;
  h.state.isListening = false;
  h.state.hasDraft = false;
  h.state.isPlayingReply = false;
  h.controller.handleKey("down");
  assert.deepEqual(h.events.at(-1), "pass:down");
});

test("VolumeKeyController prioritizes stopping playback over paused draft and supports aborting while starting", () => {
  const h = makeHarness({ isPlayingReply: true, hasDraft: true, isListening: false });

  // 1. Vii speaking while an older paused draft exists -> Vol Down stops playback instead of sending draft
  h.controller.handleKey("down");
  assert.deepEqual(h.events, ["stopPlayback"]);
  assert.equal(h.pendingTimerCount(), 0);
  assert.equal(h.state.hasDraft, true);

  // 2. Now playback is stopped -> next Vol Down (1x) schedules sending the paused draft
  h.controller.handleKey("down");
  assert.equal(h.pendingTimerCount(), 1);
  h.flushTimers();
  assert.deepEqual(h.events, ["stopPlayback", "send"]);

  // 3. While starting dictation (isBusy=true, canDiscard=true), Vol Down (2x) discards cleanly
  //    and single Vol Down does not leak through to media volume.
  h.state.isBusy = true;
  h.state.isListening = false;
  h.state.hasDraft = false;
  h.state.canDiscard = true;
  h.controller.handleKey("down");
  assert.equal(h.pendingTimerCount(), 1);
  assert.deepEqual(h.events, ["stopPlayback", "send"]);
  h.controller.handleKey("down");
  assert.equal(h.pendingTimerCount(), 0);
  assert.deepEqual(h.events, ["stopPlayback", "send", "discard"]);

  // 4. Mid-send (isBusy=true, canDiscard=false) suppresses Vol Down without passing through to volume
  h.state.isBusy = true;
  h.state.canDiscard = false;
  h.controller.handleKey("down");
  h.flushTimers();
  assert.deepEqual(h.events, ["stopPlayback", "send", "discard"]);
});
