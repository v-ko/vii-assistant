import assert from "node:assert/strict";
import test from "node:test";
import {
  SpeechBatcher,
  VoiceReplyTracker,
  formatInterruptPrompt,
} from "../web-app/src/phone/speech.ts";

test("SpeechBatcher streams markdown sentences and skips code blocks and tables", () => {
  const batcher = new SpeechBatcher();
  assert.deepEqual(batcher.feed("## Summary\nFirst sentence. Second "), ["Summary", "First sentence."]);
  assert.deepEqual(
    batcher.feed(
      "sentence with **bold** and [link](https://x.test).\n```ts\nconst ignored = 1;\n```\n| Col | Val |\n| --- | --- |\n| a | b |\nFinal line",
    ),
    ["Second sentence with bold and link."],
  );
  assert.deepEqual(batcher.flush(), ["Final line"]);
});

test("VoiceReplyTracker captures heard words from completed and active utterances on interrupt", () => {
  const tracker = new VoiceReplyTracker();
  const u1 = tracker.enqueue("First sentence finished.");
  const u2 = tracker.enqueue("Second sentence was playing.");
  tracker.enqueue("Third sentence never started.");

  tracker.markStarted(u1);
  tracker.markDone(u1);
  tracker.markStarted(u2);

  const heard = tracker.interrupt(5);
  assert.deepEqual(heard, ["finished.", "Second", "sentence", "was", "playing."]);
  assert.equal(tracker.isSpeaking, false);
  assert.equal(
    formatInterruptPrompt("Skip that", heard),
    '[I interrupted your spoken reply. The last words I heard: "finished. Second sentence was playing."]\n\nSkip that',
  );
});
