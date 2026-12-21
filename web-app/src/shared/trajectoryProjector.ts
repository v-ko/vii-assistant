// Pure projector turning a per-session sivkit trajectory store into @misli/chat-ui messages.
import type {
  ChatMessage,
  ChatPart,
  ChatVoicePromptMeta,
  ChatVoiceReplyPart,
} from "@misli/chat-ui";
import type { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import {
  type MediaRef,
  Message,
  Request as TrajectoryRequest,
  Review,
  Run,
  ToolCall,
  ToolResult,
} from "./trajectory";

// Re-export so callers importing this module register all 6 trajectory @entityType classes.
export { Message, Review, Run, ToolCall, ToolResult, TrajectoryRequest };

export function formatMediaChip(ref: MediaRef): string {
  const dims = ref.width && ref.height ? ` ${ref.width}×${ref.height}` : "";
  const label = ref.path || ref.hash || "attachment";
  return `[${ref.mime || "media"}${dims}: ${label}]`;
}

function formatToolResult(result: ToolResult | undefined): string | undefined {
  if (!result) return undefined;
  const chips = result.attachments.map(formatMediaChip);
  if (chips.length === 0) return result.text;
  return [result.text, ...chips].filter(Boolean).join("\n");
}

function parseDate(iso: string): Date | undefined {
  if (!iso) return undefined;
  const ts = Date.parse(iso);
  return Number.isNaN(ts) ? undefined : new Date(ts);
}

type TimelineItem =
  | { kind: "message"; entity: Message }
  | { kind: "tool_call"; entity: ToolCall };

function parseTimestampMs(iso: string): number | null {
  if (!iso) return null;
  const ts = Date.parse(iso);
  return Number.isNaN(ts) ? null : ts;
}

interface SequenceableItem {
  seq: number;
  created_at: string;
}

function orderRunIds(
  runs: readonly Run[],
  itemsByRun: Map<string, readonly SequenceableItem[]>,
): string[] {
  const runsById = new Map<string, Run>();
  for (const run of runs) runsById.set(run.id, run);

  const buckets: Array<{ runId: string; ts: number | null; minSeq: number }> = [];
  for (const [runId, items] of itemsByRun.entries()) {
    if (items.length === 0) continue;
    let ts = parseTimestampMs(runsById.get(runId)?.created_at ?? "");
    let minSeq = Infinity;
    for (const item of items) {
      if (item.seq < minSeq) minSeq = item.seq;
      const itemTs = parseTimestampMs(item.created_at);
      if (itemTs !== null && (ts === null || itemTs < ts)) ts = itemTs;
    }
    buckets.push({ runId, ts, minSeq });
  }

  const allHaveTs = buckets.every((b) => b.ts !== null);
  buckets.sort((a, b) => {
    if (allHaveTs) {
      const tsDiff = (a.ts as number) - (b.ts as number);
      if (tsDiff !== 0) return tsDiff;
      const seqDiff = a.minSeq - b.minSeq;
      if (seqDiff !== 0) return seqDiff;
      return a.runId.localeCompare(b.runId);
    }
    const seqDiff = a.minSeq - b.minSeq;
    if (seqDiff !== 0) return seqDiff;
    const aTs = a.ts ?? Number.POSITIVE_INFINITY;
    const bTs = b.ts ?? Number.POSITIVE_INFINITY;
    if (aTs !== bTs) return aTs - bTs;
    return a.runId.localeCompare(b.runId);
  });

  return buckets.map((b) => b.runId);
}

function sortItems(items: TimelineItem[]): TimelineItem[] {
  return [...items].sort((a, b) => {
    const seqDiff = a.entity.seq - b.entity.seq;
    if (seqDiff !== 0) return seqDiff;
    const timeDiff = a.entity.created_at.localeCompare(b.entity.created_at);
    if (timeDiff !== 0) return timeDiff;
    return a.entity.id.localeCompare(b.entity.id);
  });
}

function pushMessageAttachments(parts: ChatPart[], attachments: MediaRef[]): void {
  for (const ref of attachments) {
    if (ref.path && ref.mime?.startsWith("image/")) {
      parts.push({
        type: "image",
        src: ref.path,
        mime: ref.mime,
        alt: ref.path,
        ...(typeof ref.width === "number" ? { width: ref.width } : {}),
        ...(typeof ref.height === "number" ? { height: ref.height } : {}),
      });
    } else {
      parts.push({ type: "text", text: formatMediaChip(ref) });
    }
  }
}

/**
 * Translate incoming `entity_id@text_append` custom-op delta entries on `Message`
 * entities into standard `Message.text` field updates so sivkit's InMemoryStore
 * applies streaming appends cleanly alongside regular full-text updates.
 */
export function normalizeTextAppendFrame(raw: string, store: InMemoryStore): string {
  if (!raw.includes("@text_append")) return raw;
  let msg: { type?: string; delta?: Record<string, [string, Record<string, unknown>, Record<string, unknown>]> };
  try {
    msg = JSON.parse(raw);
  } catch {
    return raw;
  }
  if (msg.type !== "delta" || !msg.delta || typeof msg.delta !== "object") return raw;

  let changed = false;
  const nextDelta: Record<string, [string, Record<string, unknown>, Record<string, unknown>]> = {};
  for (const [key, entry] of Object.entries(msg.delta)) {
    if (!key.endsWith("@text_append") || !Array.isArray(entry) || entry.length !== 3) {
      nextDelta[key] = entry;
      continue;
    }
    const [entityId, _rev, fwd] = entry;
    const chunk = typeof fwd?.chunk === "string" ? fwd.chunk : "";
    const existing = store.findOne({ id: entityId });
    if (!(existing instanceof Message)) continue;
    changed = true;
    const prevText = existing.text;
    const prior = nextDelta[entityId];
    if (prior) {
      const priorFwdText = typeof prior[2].text === "string" ? prior[2].text : prevText;
      prior[2] = { ...prior[2], text: priorFwdText + chunk };
    } else {
      nextDelta[entityId] = [entityId, { text: prevText }, { text: prevText + chunk }];
    }
  }
  return changed ? JSON.stringify({ ...msg, delta: nextDelta }) : raw;
}

function resultKey(runId: string, callId: string): string {
  return `${runId}\0${callId}`;
}

const VOICE_REPLY_TOOL_RE = /(^|[/:._-])vii_voice_reply$/i;
const FULL_VOICE_HEADER_RE = /^\[Vii voice call active \|[^\n]*\]/;
const COMPACT_VOICE_HEADER_RE = /^\[Voice\](?=[ \t\n]|$)/;
const INTERRUPTED_NOTE_RE = /^\[Voice playback stopped after:\s*"([^\n]*)"\]/;

export interface ParsedUserVoicePrompt {
  text: string;
  voicePrompt?: ChatVoicePromptMeta;
}

/**
 * Strip leading Vii voice-call protocol prefixes (`[Vii voice call active | ...]`,
 * `[Voice]`, and `[Voice playback stopped after: "..."]`) from a user prompt and
 * return structured badge metadata for soft UI rendering.
 */
export function parseUserVoicePrompt(rawText: string): ParsedUserVoicePrompt {
  if (!rawText.startsWith("[")) return { text: rawText };
  let rest = rawText;
  let isVoice = false;
  let isSessionStart = false;
  let interruptedAfter: string | undefined;

  const fullMatch = rest.match(FULL_VOICE_HEADER_RE);
  if (fullMatch) {
    isVoice = true;
    isSessionStart = true;
    rest = rest.slice(fullMatch[0].length).replace(/^[ \t]*\r?\n/, "");
  } else {
    const compactMatch = rest.match(COMPACT_VOICE_HEADER_RE);
    if (compactMatch) {
      isVoice = true;
      rest = rest.slice(compactMatch[0].length);
      if (rest.startsWith("\r\n") || rest.startsWith("\n")) {
        rest = rest.replace(/^\r?\n/, "");
      } else {
        rest = rest.replace(/^[ \t]+/, "");
      }
    }
  }

  const interruptMatch = rest.match(INTERRUPTED_NOTE_RE);
  if (interruptMatch) {
    const snippet = interruptMatch[1].trim();
    if (snippet) interruptedAfter = snippet;
    rest = rest.slice(interruptMatch[0].length);
  }

  if (!isVoice && !interruptedAfter) {
    return { text: rawText };
  }

  const text = rest.replace(/^(?:[ \t]*\r?\n)+/, "");
  const voicePrompt: ChatVoicePromptMeta = {
    isVoice,
    ...(isSessionStart ? { isSessionStart: true } : {}),
    ...(interruptedAfter ? { interruptedAfter } : {}),
  };
  return { text, voicePrompt };
}

export function isVoiceReplyToolName(name: string): boolean {
  return VOICE_REPLY_TOOL_RE.test((name || "").trim());
}

function tryParseJsonRecord(raw: string | undefined): Record<string, unknown> | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    // Ignore non-JSON or partially streamed JSON.
  }
  return null;
}

function parseVoiceReplyResult(raw: string | undefined): Record<string, unknown> | null {
  const direct = tryParseJsonRecord(raw);
  if (!direct) return null;
  if (typeof direct.reply_id === "string" || typeof direct.duration_ms === "number") {
    return direct;
  }
  // Unwrap MCP content-array envelope if a harness stored the raw tool result JSON.
  if (Array.isArray(direct.content)) {
    for (const item of direct.content) {
      if (item && typeof item === "object" && typeof (item as { text?: unknown }).text === "string") {
        const inner = tryParseJsonRecord((item as { text: string }).text);
        if (inner) return inner;
      }
    }
  }
  return direct;
}

function buildVoiceReplyPart(
  call: ToolCall,
  result: ToolResult | undefined,
  isPending: boolean,
  isError: boolean,
): ChatVoiceReplyPart {
  const args = tryParseJsonRecord(call.arguments);
  const res = parseVoiceReplyResult(result?.text);
  const speechText =
    typeof args?.speech === "string"
      ? args.speech
      : typeof args?.speech_text === "string"
        ? args.speech_text
        : "";
  const summary =
    typeof args?.summary === "string" && args.summary.trim()
      ? args.summary.trim()
      : speechText.slice(0, 120);
  const replyId = typeof res?.reply_id === "string" && res.reply_id ? res.reply_id : undefined;
  const durationMs =
    typeof res?.duration_ms === "number" && Number.isFinite(res.duration_ms)
      ? res.duration_ms
      : undefined;
  const errorMessage = isError
    ? (typeof res?.error === "string" && res.error) || result?.text || "Voice reply failed"
    : undefined;
  return {
    type: "voice-reply",
    ...(replyId ? { replyId } : {}),
    summary,
    speechText,
    ...(durationMs !== undefined ? { durationMs } : {}),
    status: isError ? "error" : isPending ? "running" : "complete",
    isError,
    ...(errorMessage ? { errorMessage } : {}),
  };
}

export interface SyncedVoiceReplyRef {
  id: string;
  summary: string;
  speech: string;
  duration_ms: number;
  status: string;
  created_at: string;
}

/**
 * Fill in `replyId` / `durationMs` on projected `voice-reply` cards when the upstream harness
 * (e.g. T3 `dynamic_tool` with `inline_work_output = 0`) omitted raw tool output JSON.
 * Matches unmatched cards deterministically against the session's synced `VoiceReply` entities.
 */
export function enrichVoiceReplyMessages(
  messages: ChatMessage[],
  voiceReplies: readonly SyncedVoiceReplyRef[],
): ChatMessage[] {
  if (messages.length === 0 || voiceReplies.length === 0) return messages;

  const usedIds = new Set<string>();
  let needsWork = false;
  for (const msg of messages) {
    for (const part of msg.parts) {
      if (part.type === "voice-reply") {
        if (part.replyId) usedIds.add(part.replyId);
        else if (part.status !== "running" && !part.isError) needsWork = true;
      }
    }
  }
  if (!needsWork) return messages;

  const sorted = [...voiceReplies].sort((a, b) => a.created_at.localeCompare(b.created_at));
  const normalize = (s: string) => s.trim().replace(/\s+/g, " ");

  const claimMatch = (speechText: string, summary: string): SyncedVoiceReplyRef | null => {
    const normSpeech = normalize(speechText);
    if (normSpeech) {
      for (const vr of sorted) {
        if (usedIds.has(vr.id)) continue;
        if (normalize(vr.speech) === normSpeech) {
          usedIds.add(vr.id);
          return vr;
        }
      }
    }
    const normSummary = normalize(summary);
    if (normSummary) {
      for (const vr of sorted) {
        if (usedIds.has(vr.id)) continue;
        if (normalize(vr.summary) === normSummary) {
          usedIds.add(vr.id);
          return vr;
        }
      }
    }
    return null;
  };

  let changed = false;
  const out = messages.map((msg) => {
    let msgChanged = false;
    const parts = msg.parts.map((part) => {
      if (part.type !== "voice-reply" || part.replyId || part.status === "running" || part.isError) {
        return part;
      }
      const matched = claimMatch(part.speechText, part.summary);
      if (!matched) return part;
      msgChanged = true;
      changed = true;
      if (matched.status !== "ready" && matched.status !== "streaming") {
        return {
          ...part,
          status: "error" as const,
          isError: true,
          errorMessage: part.errorMessage || "Audio unavailable",
        };
      }
      return {
        ...part,
        replyId: matched.id,
        durationMs: part.durationMs ?? (matched.duration_ms > 0 ? matched.duration_ms : undefined),
      };
    });
    return msgChanged ? { ...msg, parts } : msg;
  });

  return changed ? out : messages;
}

/** Project flat trajectory entities in *store* to ordered @misli/chat-ui ChatMessage items. */
export function projectTrajectoryMessages(store: InMemoryStore): ChatMessage[] {
  const runs: Run[] = [];
  const itemsByRun = new Map<string, TimelineItem[]>();
  const resultsByRunCall = new Map<string, ToolResult>();

  for (const entity of store.find({})) {
    if (entity instanceof Run) {
      runs.push(entity);
    } else if (entity instanceof Message) {
      const list = itemsByRun.get(entity.run_id) ?? [];
      list.push({ kind: "message", entity });
      itemsByRun.set(entity.run_id, list);
    } else if (entity instanceof ToolCall) {
      const list = itemsByRun.get(entity.run_id) ?? [];
      list.push({ kind: "tool_call", entity });
      itemsByRun.set(entity.run_id, list);
    } else if (entity instanceof ToolResult) {
      resultsByRunCall.set(resultKey(entity.run_id, entity.call_id), entity);
    }
  }

  const itemsForOrdering = new Map<string, SequenceableItem[]>();
  for (const [runId, items] of itemsByRun.entries()) {
    itemsForOrdering.set(
      runId,
      items.map((item) => item.entity),
    );
  }
  const orderedRunIds = orderRunIds(runs, itemsForOrdering);

  const out: ChatMessage[] = [];

  for (const runId of orderedRunIds) {
    const items = sortItems(itemsByRun.get(runId) ?? []);
    let assistantId: string | null = null;
    let assistantCreatedAt: Date | undefined;
    let assistantParts: ChatPart[] = [];
    let assistantRunning = false;
    let assistantError = false;

    const flushAssistant = () => {
      if (!assistantId || assistantParts.length === 0) {
        assistantId = null;
        assistantCreatedAt = undefined;
        assistantParts = [];
        assistantRunning = false;
        assistantError = false;
        return;
      }
      out.push({
        id: assistantId,
        role: "assistant",
        parts: assistantParts,
        createdAt: assistantCreatedAt,
        status: assistantRunning ? "running" : assistantError ? "error" : "complete",
      });
      assistantId = null;
      assistantCreatedAt = undefined;
      assistantParts = [];
      assistantRunning = false;
      assistantError = false;
    };

    for (const item of items) {
      if (item.kind === "message") {
        const msg = item.entity;
        if (msg.role === "user" || msg.role === "system") {
          flushAssistant();
          const parts: ChatPart[] = [];
          const parsedVoice = msg.role === "user" ? parseUserVoicePrompt(msg.text) : null;
          const displayText = parsedVoice ? parsedVoice.text : msg.text;
          if (displayText) parts.push({ type: "text", text: displayText });
          pushMessageAttachments(parts, msg.attachments);
          if (parts.length === 0) parts.push({ type: "text", text: "" });
          out.push({
            id: msg.id,
            role: msg.role,
            parts,
            createdAt: parseDate(msg.created_at),
            ...(parsedVoice?.voicePrompt ? { voicePrompt: parsedVoice.voicePrompt } : {}),
          });
          continue;
        }

        if (!assistantId) {
          assistantId = msg.id;
          assistantCreatedAt = parseDate(msg.created_at);
        }
        if (msg.status === "streaming") assistantRunning = true;
        else if (msg.status === "error") assistantError = true;
        if (msg.kind === "reasoning") {
          if (msg.text) assistantParts.push({ type: "reasoning", text: msg.text });
        } else {
          if (msg.text) assistantParts.push({ type: "text", text: msg.text });
          pushMessageAttachments(assistantParts, msg.attachments);
        }
      } else {
        const call = item.entity;
        if (!assistantId) {
          assistantId = call.id;
          assistantCreatedAt = parseDate(call.created_at);
        }
        const result = resultsByRunCall.get(resultKey(call.run_id, call.call_id));
        const isPending =
          !result &&
          (call.status === "pending" ||
            call.status === "running" ||
            call.status === "awaiting_approval");
        const isError =
          Boolean(result?.is_error) ||
          call.status === "error" ||
          call.status === "failed";
        if (isPending) assistantRunning = true;
        if (isVoiceReplyToolName(call.name)) {
          assistantParts.push(buildVoiceReplyPart(call, result, isPending, isError));
        } else {
          assistantParts.push({
            type: "tool-call",
            toolCallId: call.call_id || call.id,
            toolName: call.name || "tool",
            argsText: call.arguments,
            result: formatToolResult(result),
            isError,
            status: isError ? "error" : isPending ? "running" : "complete",
          });
        }
      }
    }
    flushAssistant();
  }

  return out;
}

/** Return the text of the most recent assistant text Message in *store*, or "". */
export function extractLatestAssistantText(store: InMemoryStore): string {
  const runs: Run[] = [];
  const messagesByRun = new Map<string, Message[]>();
  for (const entity of store.find({})) {
    if (entity instanceof Run) {
      runs.push(entity);
    } else if (
      entity instanceof Message &&
      entity.role === "assistant" &&
      entity.kind === "text"
    ) {
      const list = messagesByRun.get(entity.run_id) ?? [];
      list.push(entity);
      messagesByRun.set(entity.run_id, list);
    }
  }
  const orderedRunIds = orderRunIds(runs, messagesByRun);
  for (let i = orderedRunIds.length - 1; i >= 0; i--) {
    const msgs = messagesByRun.get(orderedRunIds[i]);
    if (!msgs || msgs.length === 0) continue;
    const sorted = [...msgs].sort(
      (a, b) =>
        a.seq - b.seq ||
        a.created_at.localeCompare(b.created_at) ||
        a.id.localeCompare(b.id),
    );
    return sorted[sorted.length - 1].text;
  }
  return "";
}
