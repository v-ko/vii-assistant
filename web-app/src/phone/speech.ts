// Markdown-aware sentence batching and heard-words tracking for on-device TTS.

const FENCES = ["```", "~~~"] as const;
const SENTENCE_END = /[.!?]+["')\]]*(?=\s)/g;
const LINE_MARK = /^\s*(?:#+|>+|[-*+]|\d+[.)])\s+/;
const LINK = /\[([^\]]*)\]\([^)]*\)/g;
const MARKS = /[*`]+|~~/g;

export const CONTEXT_WORDS = 30;

function splitSentences(text: string): string[] {
  const pieces: string[] = [];
  let last = 0;
  SENTENCE_END.lastIndex = 0;
  for (const match of text.matchAll(SENTENCE_END)) {
    const end = match.index! + match[0].length;
    pieces.push(text.slice(last, end));
    last = end;
  }
  pieces.push(text.slice(last));
  return pieces;
}

function speakable(text: string): string {
  const cleaned = text
    .replace(LINE_MARK, "")
    .replace(LINK, "$1")
    .replace(MARKS, "");
  return cleaned.trim().replace(/\s+/g, " ");
}

/** Cuts streamed markdown into speakable sentences, skipping fenced code blocks and tables. */
export class SpeechBatcher {
  private buffer = "";
  private inCode = false;
  private midLine = false;

  reset(): void {
    this.buffer = "";
    this.inCode = false;
    this.midLine = false;
  }

  feed(chunk: string): string[] {
    this.buffer += chunk;
    return this.take(false);
  }

  flush(): string[] {
    return this.take(true);
  }

  private take(final: boolean): string[] {
    const sentences: string[] = [];
    while (this.buffer.length > 0) {
      const nl = this.buffer.indexOf("\n");
      const hasNewline = nl !== -1;
      const line = hasNewline ? this.buffer.slice(0, nl) : this.buffer;
      const rest = hasNewline ? this.buffer.slice(nl + 1) : "";
      const start = this.midLine ? "" : line.trimStart();

      if (hasNewline || final) {
        this.buffer = rest;
        this.midLine = false;
        if (FENCES.some((f) => start.startsWith(f))) {
          this.inCode = !this.inCode;
        } else if (!this.inCode && !start.startsWith("|")) {
          sentences.push(...splitSentences(line));
        }
        continue;
      }

      if (
        this.inCode ||
        (!this.midLine &&
          (FENCES.some((f) => f.startsWith(start) || start.startsWith(f)) ||
            start.startsWith("|")))
      ) {
        break;
      }

      SENTENCE_END.lastIndex = 0;
      let lastEnd = 0;
      for (const match of line.matchAll(SENTENCE_END)) {
        lastEnd = match.index! + match[0].length;
      }
      if (lastEnd > 0) {
        sentences.push(...splitSentences(line.slice(0, lastEnd)));
        this.buffer = line.slice(lastEnd);
        this.midLine = true;
      }
      break;
    }
    return sentences.map(speakable).filter(Boolean);
  }
}

/** Tracks queued and spoken TTS utterances to capture heard words on user interruption. */
export class VoiceReplyTracker {
  private nextId = 0;
  private queued = new Map<string, string>();
  private activeIds = new Set<string>();
  private heardWords: string[] = [];

  get isSpeaking(): boolean {
    return this.queued.size > 0;
  }

  enqueue(text: string): string {
    const id = `u${++this.nextId}`;
    this.queued.set(id, text);
    return id;
  }

  markStarted(id: string): void {
    const text = this.queued.get(id);
    if (!text) return;
    this.activeIds.add(id);
  }

  markDone(id: string): void {
    const text = this.queued.get(id);
    this.queued.delete(id);
    this.activeIds.delete(id);
    if (text) {
      this.appendHeard(text);
    }
  }

  markFailed(id: string): void {
    this.queued.delete(id);
    this.activeIds.delete(id);
  }

  /** Stops tracking and returns the last N words that finished or were currently playing. */
  interrupt(maxWords = CONTEXT_WORDS): string[] {
    for (const id of this.activeIds) {
      const text = this.queued.get(id);
      if (text) this.appendHeard(text);
    }
    this.queued.clear();
    this.activeIds.clear();
    return this.heardWords.slice(-maxWords);
  }

  reset(): void {
    this.queued.clear();
    this.activeIds.clear();
    this.heardWords = [];
  }

  private appendHeard(text: string): void {
    const words = text.trim().split(/\s+/).filter(Boolean);
    this.heardWords.push(...words);
    if (this.heardWords.length > 200) {
      this.heardWords = this.heardWords.slice(-200);
    }
  }
}

export function formatInterruptPrompt(prompt: string, heardWords: string[]): string {
  if (heardWords.length === 0) return prompt;
  const note = `[I interrupted your spoken reply. The last words I heard: "${heardWords.join(" ")}"]`;
  return `${note}\n\n${prompt}`;
}
