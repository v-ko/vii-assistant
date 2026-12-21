import assert from "node:assert/strict";
import test from "node:test";
import { groupChatParts } from "../../chat-ui/src/types";
import { Delta } from "sivkit/model/Delta";
import { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import {
  AgentSettings,
  parseAgentCatalog,
} from "../web-app/src/shared/entities";
import {
  AgentRpcClient,
  RpcError,
  type RpcTransport,
} from "../web-app/src/shared/rpcClient";
import {
  Message,
  Run,
  ToolCall,
  ToolResult,
} from "../web-app/src/shared/trajectory";
import { phoneActions } from "../web-app/src/phone/actions";
import { PhoneAppViewState } from "../web-app/src/phone/viewState";
import {
  enrichVoiceReplyMessages,
  extractLatestAssistantText,
  normalizeTextAppendFrame,
  projectTrajectoryMessages,
} from "../web-app/src/shared/trajectoryProjector";

test("projectTrajectoryMessages orders runs/seq, pairs tool results, renders media chips, and tracks streaming", () => {
  const store = new InMemoryStore();
  store.insertOne(
    Run.create({ id: "r1", agent: "codex", status: "done", created_at: "2026-11-28T10:00:00Z" }),
  );
  store.insertOne(
    Message.create({
      id: "m1",
      run_id: "r1",
      seq: 1,
      role: "user",
      kind: "text",
      text: "Check screenshot",
      attachments: [
        { hash: "abc", path: "ab/abc.png", mime: "image/png", width: 1280, height: 720, byte_size: 4096 },
      ],
      created_at: "2026-11-28T10:00:01Z",
    }),
  );
  store.insertOne(
    Message.create({
      id: "m2",
      run_id: "r1",
      seq: 2,
      role: "assistant",
      kind: "reasoning",
      text: "Inspecting diff first",
      created_at: "2026-11-28T10:00:02Z",
    }),
  );
  store.insertOne(
    ToolCall.create({
      id: "tc1",
      run_id: "r1",
      seq: 3,
      call_id: "call-1",
      name: "git_diff",
      arguments: '{"file":"a.ts"}',
      status: "complete",
      created_at: "2026-11-28T10:00:03Z",
    }),
  );
  store.insertOne(
    ToolResult.create({
      id: "tr1",
      run_id: "r1",
      seq: 4,
      call_id: "call-1",
      is_error: false,
      text: "+1 -0",
      created_at: "2026-11-28T10:00:04Z",
    }),
  );
  store.insertOne(
    Message.create({
      id: "m3",
      run_id: "r1",
      seq: 5,
      role: "assistant",
      kind: "text",
      text: "Looks good",
      status: "streaming",
      created_at: "2026-11-28T10:00:05Z",
    }),
  );

  const projected = projectTrajectoryMessages(store);
  assert.equal(projected.length, 2);

  // User message includes text + inline image part.
  assert.equal(projected[0].role, "user");
  assert.deepEqual(projected[0].parts, [
    { type: "text", text: "Check screenshot" },
    {
      type: "image",
      src: "ab/abc.png",
      mime: "image/png",
      alt: "ab/abc.png",
      width: 1280,
      height: 720,
    },
  ]);

  // Assistant message groups reasoning, paired tool-call/result, and streaming text.
  assert.equal(projected[1].role, "assistant");
  assert.equal(projected[1].status, "running");
  const parts = projected[1].parts;
  assert.equal(parts.length, 3);
  assert.deepEqual(parts[0], { type: "reasoning", text: "Inspecting diff first" });
  assert.deepEqual(parts[1], {
    type: "tool-call",
    toolCallId: "call-1",
    toolName: "git_diff",
    argsText: '{"file":"a.ts"}',
    result: "+1 -0",
    isError: false,
    status: "complete",
  });
  assert.deepEqual(parts[2], { type: "text", text: "Looks good" });

  assert.equal(extractLatestAssistantText(store), "Looks good");

  // Second run reusing the same call_id must NOT overwrite run 1's tool result, and pending calls mark running.
  store.insertOne(
    Run.create({ id: "r2", agent: "codex", status: "done", created_at: "2026-11-28T10:01:00Z" }),
  );
  store.insertOne(
    ToolCall.create({
      id: "tc2",
      run_id: "r2",
      seq: 1,
      call_id: "call-1",
      name: "git_status",
      arguments: "{}",
      status: "complete",
      created_at: "2026-11-28T10:01:01Z",
    }),
  );
  store.insertOne(
    ToolResult.create({
      id: "tr2",
      run_id: "r2",
      seq: 2,
      call_id: "call-1",
      is_error: true,
      text: "dirty tree",
      created_at: "2026-11-28T10:01:02Z",
    }),
  );
  store.insertOne(
    ToolCall.create({
      id: "tc3",
      run_id: "r2",
      seq: 3,
      call_id: "call-2",
      name: "shell",
      arguments: '{"cmd":"ls"}',
      status: "awaiting_approval",
      created_at: "2026-11-28T10:01:03Z",
    }),
  );

  // Incoming entity_id@text_append frame translates cleanly into a Message.text delta.
  const appendRaw = JSON.stringify({
    type: "delta",
    seq: 2,
    base_seq: 1,
    delta: { "m3@text_append": ["m3", {}, { chunk: ", ship it!" }] },
  });
  const normalized = JSON.parse(normalizeTextAppendFrame(appendRaw, store));
  store.applyDelta(new Delta(normalized.delta));

  const updated = projectTrajectoryMessages(store);
  assert.equal(updated.length, 3);
  const r1Parts = updated[1].parts;
  const r2Parts = updated[2].parts;
  assert.equal(r1Parts[1].type === "tool-call" && r1Parts[1].result, "+1 -0");
  assert.equal(r1Parts[1].type === "tool-call" && r1Parts[1].isError, false);
  assert.deepEqual(r1Parts[2], { type: "text", text: "Looks good, ship it!" });
  assert.equal(updated[2].status, "running");
  assert.deepEqual(r2Parts[0], {
    type: "tool-call",
    toolCallId: "call-1",
    toolName: "git_status",
    argsText: "{}",
    result: "dirty tree",
    isError: true,
    status: "error",
  });
  assert.deepEqual(r2Parts[1], {
    type: "tool-call",
    toolCallId: "call-2",
    toolName: "shell",
    argsText: '{"cmd":"ls"}',
    result: undefined,
    isError: false,
    status: "running",
  });
  assert.equal(extractLatestAssistantText(store), "Looks good, ship it!");
});

test("AgentRpcClient queues until open, resolves results, maps errors, and rejects on close or send failure", async () => {
  let open = false;
  let throwOnSend = false;
  const sent: string[] = [];
  let onOpenCb: (() => void) | null = null;
  let onMsgCb: ((t: string) => void) | null = null;
  let onCloseCb: (() => void) | null = null;

  const transport: RpcTransport = {
    isOpen: () => open,
    send: (t) => {
      if (throwOnSend) throw new Error("socket broken");
      sent.push(t);
    },
    onOpen: (cb) => { onOpenCb = cb; },
    onMessage: (cb) => { onMsgCb = cb; },
    onClose: (cb) => { onCloseCb = cb; },
    close: () => { open = false; },
  };

  const client = new AgentRpcClient(transport);

  // Call before open queues the frame and flushes when open fires.
  const p1 = client.sendPrompt("t3:s1", " hello ");
  assert.equal(sent.length, 0);
  open = true;
  onOpenCb!();
  assert.equal(sent.length, 1);
  const req1 = JSON.parse(sent[0]);
  assert.equal(req1.method, "send_prompt");
  assert.deepEqual(req1.params, { session_id: "t3:s1", text: "hello" });
  onMsgCb!(JSON.stringify({ id: req1.id, result: { turn_id: "turn-9" } }));
  assert.deepEqual(await p1, { turn_id: "turn-9" });

  // Server-push notifications (no id) reach onEvent listeners without disturbing pending RPC calls.
  const events: Array<{ event: string; params: Record<string, unknown> }> = [];
  const off = client.onEvent((event, params) => events.push({ event, params }));
  const pDict = client.startDictation();
  const reqDict = JSON.parse(sent[sent.length - 1]);
  assert.equal(reqDict.method, "dictation.start");
  onMsgCb!(JSON.stringify({ id: reqDict.id, result: { dictation_id: "d1" } }));
  assert.deepEqual(await pDict, { dictation_id: "d1" });
  onMsgCb!(JSON.stringify({ event: "dictation.text", params: { dictation_id: "d1", text: "chunk one" } }));
  assert.deepEqual(events, [{ event: "dictation.text", params: { dictation_id: "d1", text: "chunk one" } }]);
  off();

  // AgentSettings parses synced harness/model/effort catalog and createSession forwards selection.
  const settings = new AgentSettings({
    default_provider: "codex",
    default_model: "gpt-6.2-sol",
    default_effort_option_id: "reasoningEffort",
    default_effort: "high",
    default_workspace: "/sync/projects/misli",
    catalog_json: JSON.stringify({
      backends: [
        {
          name: "t3",
          label: "T3 Code",
          providers: [
            {
              id: "codex",
              name: "Codex",
              driver: "codex",
              status: "ready",
              models: [
                {
                  slug: "gpt-6.2-sol",
                  name: "GPT-6.2-Sol",
                  effort: {
                    id: "reasoningEffort",
                    label: "Reasoning",
                    defaultValue: "low",
                    values: [
                      { id: "low", label: "Low", isDefault: true },
                      { id: "high", label: "High" },
                    ],
                  },
                },
              ],
            },
          ],
          projects: [{ id: "p1", title: "misli", workspaceRoot: "/sync/projects/misli" }],
        },
      ],
    }),
  });
  const parsedCatalog = parseAgentCatalog(settings.catalog_json);
  assert.equal(parsedCatalog.backends[0].providers[0].models[0].effort?.id, "reasoningEffort");

  const pCreate = client.createSession({
    workingDirectory: "/sync/projects/misli",
    backend: "t3",
    provider: "codex",
    model: "gpt-6.2-sol",
    effortOptionId: "reasoningEffort",
    effort: "high",
  });
  const reqCreate = JSON.parse(sent[sent.length - 1]);
  assert.equal(reqCreate.method, "create_session");
  assert.deepEqual(reqCreate.params, {
    working_directory: "/sync/projects/misli",
    backend: "t3",
    provider: "codex",
    model: "gpt-6.2-sol",
    effort_option_id: "reasoningEffort",
    effort: "high",
  });
  onMsgCb!(JSON.stringify({ id: reqCreate.id, result: { session_id: "t3:new-1" } }));
  assert.deepEqual(await pCreate, { session_id: "t3:new-1" });

  // Server error maps to RpcError with code and message.
  const p2 = client.cancelTurn("t3:missing");
  const req2 = JSON.parse(sent[sent.length - 1]);
  onMsgCb!(JSON.stringify({ id: req2.id, error: { code: "not_found", message: "missing" } }));
  await assert.rejects(p2, (err: unknown) => err instanceof RpcError && err.code === "not_found");

  // Synchronous send failure rejects immediately instead of hanging.
  throwOnSend = true;
  await assert.rejects(
    client.cancelTurn("t3:s1"),
    (err: unknown) => err instanceof RpcError && err.code === "send_failed",
  );
  throwOnSend = false;

  // Unexpected close rejects in-flight calls AND any subsequent call on the dead client.
  const p3 = client.resolvePermission("p1", "approve");
  onCloseCb!();
  await assert.rejects(p3, (err: unknown) => err instanceof RpcError && err.code === "disconnected");
  await assert.rejects(
    client.cancelTurn("t3:s1"),
    (err: unknown) => err instanceof RpcError && err.code === "disconnected",
  );
});

test("projectTrajectoryMessages renders vii_voice_reply calls as top-level voice-reply cards", () => {
  const store = new InMemoryStore();
  store.insertOne(
    Run.create({ id: "r1", agent: "codex", status: "done", created_at: "2026-11-28T10:00:00Z" }),
  );
  store.insertOne(
    ToolCall.create({
      id: "tc1",
      run_id: "r1",
      seq: 1,
      call_id: "c1",
      name: "git_status",
      arguments: "{}",
      status: "complete",
      created_at: "2026-11-28T10:00:01Z",
    }),
  );
  store.insertOne(
    ToolResult.create({
      id: "tr1",
      run_id: "r1",
      seq: 2,
      call_id: "c1",
      is_error: false,
      text: "clean",
      created_at: "2026-11-28T10:00:02Z",
    }),
  );
  // Prefixed MCP tool name with real MCP `speech` argument & content-array result wrapper.
  store.insertOne(
    ToolCall.create({
      id: "tc2",
      run_id: "r1",
      seq: 3,
      call_id: "c2",
      name: "mcp__vii__vii_voice_reply",
      arguments: JSON.stringify({
        session_id: "t3:s1",
        speech: "All tests pass and the build is green.",
        summary: "Tests pass; build green",
      }),
      status: "complete",
      created_at: "2026-11-28T10:00:03Z",
    }),
  );
  store.insertOne(
    ToolResult.create({
      id: "tr2",
      run_id: "r1",
      seq: 4,
      call_id: "c2",
      is_error: false,
      text: JSON.stringify({
        content: [
          {
            type: "text",
            text: JSON.stringify({ reply_id: "vr-42", duration_ms: 2800, delivered: "live" }),
          },
        ],
      }),
      created_at: "2026-11-28T10:00:04Z",
    }),
  );
  // Failed voice reply call surfaces errorMessage.
  store.insertOne(
    ToolCall.create({
      id: "tc3",
      run_id: "r1",
      seq: 5,
      call_id: "c3",
      name: "vii-vii_voice_reply",
      arguments: JSON.stringify({
        session_id: "t3:s1",
        speech: "Second attempt.",
        summary: "Second attempt",
      }),
      status: "error",
      created_at: "2026-11-28T10:00:05Z",
    }),
  );
  store.insertOne(
    ToolResult.create({
      id: "tr3",
      run_id: "r1",
      seq: 6,
      call_id: "c3",
      is_error: true,
      text: "TTS server unavailable",
      created_at: "2026-11-28T10:00:06Z",
    }),
  );

  const projected = projectTrajectoryMessages(store);
  assert.equal(projected.length, 1);
  assert.equal(projected[0].parts.length, 3);
  assert.equal(projected[0].parts[0].type, "tool-call");
  assert.deepEqual(projected[0].parts[1], {
    type: "voice-reply",
    replyId: "vr-42",
    summary: "Tests pass; build green",
    speechText: "All tests pass and the build is green.",
    durationMs: 2800,
    status: "complete",
    isError: false,
  });
  assert.deepEqual(projected[0].parts[2], {
    type: "voice-reply",
    summary: "Second attempt",
    speechText: "Second attempt.",
    status: "error",
    isError: true,
    errorMessage: "TTS server unavailable",
  });

  // groupChatParts keeps voice-reply cards separate from tool-groups.
  const grouped = groupChatParts(projected[0].parts);
  assert.deepEqual(
    grouped.map((g) => g.type),
    ["tool-group", "voice-reply", "voice-reply"],
  );

  // When T3 omits dynamic_tool output (ToolResult.text falls back to title), enrichVoiceReplyMessages
  // binds replyId and durationMs from synced VoiceReply entities without stealing already-bound IDs.
  store.insertOne(
    ToolCall.create({
      id: "tc4",
      run_id: "r1",
      seq: 7,
      call_id: "c4",
      name: "vii.vii_voice_reply",
      arguments: JSON.stringify({
        session_id: "t3:s1",
        speech: "Spoken via dynamic tool without inline output.",
        summary: "Dynamic tool reply",
      }),
      status: "complete",
      created_at: "2026-11-28T10:00:07Z",
    }),
  );
  store.insertOne(
    ToolResult.create({
      id: "tr4",
      run_id: "r1",
      seq: 8,
      call_id: "c4",
      is_error: false,
      text: "vii voice reply",
      created_at: "2026-11-28T10:00:08Z",
    }),
  );
  const enriched = enrichVoiceReplyMessages(projectTrajectoryMessages(store), [
    {
      id: "vr-42",
      summary: "Tests pass; build green",
      speech: "All tests pass and the build is green.",
      duration_ms: 2800,
      status: "ready",
      created_at: "2026-11-28T10:00:04Z",
    },
    {
      id: "vreply:dyn99",
      summary: "Dynamic tool reply",
      speech: "Spoken via dynamic tool without inline output.",
      duration_ms: 6150,
      status: "ready",
      created_at: "2026-11-28T10:00:08Z",
    },
  ]);
  assert.deepEqual(enriched[0].parts[3], {
    type: "voice-reply",
    replyId: "vreply:dyn99",
    summary: "Dynamic tool reply",
    speechText: "Spoken via dynamic tool without inline output.",
    durationMs: 6150,
    status: "complete",
    isError: false,
  });
});

test("PhoneAppViewState merges live partial dictation into composerText and never strands partial on stop or error", () => {
  const prevStorage = globalThis.localStorage;
  const store = new Map<string, string>();
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, val: string) => store.set(key, String(val)),
      removeItem: (key: string) => store.delete(key),
    },
  });

  try {
    const state = new PhoneAppViewState(false);

    // Typed prefix + incremental partial updates combine in natural order without mutating prompt.
    phoneActions.setPrompt(state, "Check logs:\n");
    phoneActions.setSttState(state, true, "");
    phoneActions.setPartial(state, "first chunk");
    assert.equal(state.composerText, "Check logs:\nfirst chunk");
    assert.equal(state.draftText, "Check logs:\nfirst chunk");
    assert.equal(state.prompt, "Check logs:\n");

    phoneActions.setPartial(state, "first chunk and second");
    assert.equal(state.composerText, "Check logs:\nfirst chunk and second");

    // Unexpected stop/error commits already-transcribed partial into prompt so nothing is lost or stranded.
    phoneActions.setSttState(state, false, "Connection lost during dictation");
    assert.equal(state.listening, false);
    assert.equal(state.partial, "");
    assert.equal(state.prompt, "Check logs:\nfirst chunk and second");
    assert.equal(state.composerText, "Check logs:\nfirst chunk and second");
    assert.equal(state.voiceError, "Connection lost during dictation");

    // Next dictation finishes cleanly with appendSttResult without duplicating partial text.
    phoneActions.setSttState(state, true, "");
    phoneActions.setPartial(state, "and third");
    assert.equal(state.composerText, "Check logs:\nfirst chunk and second and third");
    phoneActions.appendSttResult(state, "and third final");
    phoneActions.setSttState(state, false);
    assert.equal(state.partial, "");
    assert.equal(state.prompt, "Check logs:\nfirst chunk and second and third final");

    // Pause commits partial; clearDraft wipes everything.
    phoneActions.setSttState(state, true, "");
    phoneActions.setPartial(state, "trailing thought");
    phoneActions.pauseListening(state);
    assert.equal(state.listening, false);
    assert.equal(state.partial, "");
    assert.equal(state.prompt, "Check logs:\nfirst chunk and second and third final trailing thought");

    phoneActions.clearDraft(state);
    assert.equal(state.prompt, "");
    assert.equal(state.partial, "");
    assert.equal(state.composerText, "");
  } finally {
    Object.defineProperty(globalThis, "localStorage", {
      configurable: true,
      value: prevStorage,
    });
  }
});

test("projectTrajectoryMessages strips Vii voice headers into voicePrompt badges", () => {
  const store = new InMemoryStore();
  store.insertOne(
    Run.create({ id: "r1", agent: "codex", status: "done", created_at: "2026-12-10T22:00:00Z" }),
  );
  // 1. Session-start full header (contains nested `[Voice]` literal inside instructions)
  store.insertOne(
    Message.create({
      id: "m1",
      run_id: "r1",
      seq: 1,
      role: "user",
      kind: "text",
      status: "complete",
      text:
        '[Vii voice call active | session_id="t3:abc". Reply verbally to this and any `[Voice]`-prefixed user messages using MCP tool `vii_voice_reply`.]\n\n' +
        "How are the tests looking?",
      created_at: "2026-12-10T22:00:01Z",
    }),
  );
  // 2. Follow-up compact `[Voice]` turn with interrupted-playback note
  store.insertOne(
    Message.create({
      id: "m2",
      run_id: "r1",
      seq: 2,
      role: "user",
      kind: "text",
      status: "complete",
      text: '[Voice]\n[Voice playback stopped after: "First we check auth"]\n\nSkip to tokens.',
      created_at: "2026-12-10T22:00:02Z",
    }),
  );
  // 3. Single-line follow-up `[Voice]` turn without interruption
  store.insertOne(
    Message.create({
      id: "m3",
      run_id: "r1",
      seq: 3,
      role: "user",
      kind: "text",
      status: "complete",
      text: "[Voice] Looks good, ship it.",
      created_at: "2026-12-10T22:00:03Z",
    }),
  );
  // 4. Plain typed message (including a bracketed word that is not a Vii header) stays untouched
  store.insertOne(
    Message.create({
      id: "m4",
      run_id: "r1",
      seq: 4,
      role: "user",
      kind: "text",
      status: "complete",
      text: "[Voiceover] plain typed message",
      created_at: "2026-12-10T22:00:04Z",
    }),
  );

  const projected = projectTrajectoryMessages(store);
  assert.equal(projected.length, 4);

  assert.deepEqual(projected[0].parts, [{ type: "text", text: "How are the tests looking?" }]);
  assert.deepEqual(projected[0].voicePrompt, { isVoice: true, isSessionStart: true });

  assert.deepEqual(projected[1].parts, [{ type: "text", text: "Skip to tokens." }]);
  assert.deepEqual(projected[1].voicePrompt, {
    isVoice: true,
    interruptedAfter: "First we check auth",
  });

  assert.deepEqual(projected[2].parts, [{ type: "text", text: "Looks good, ship it." }]);
  assert.deepEqual(projected[2].voicePrompt, { isVoice: true });

  assert.deepEqual(projected[3].parts, [{ type: "text", text: "[Voiceover] plain typed message" }]);
  assert.equal(projected[3].voicePrompt, undefined);
});

test("projectTrajectoryMessages and extractLatestAssistantText keep imported and inherited history before newer runs", () => {
  // 1. Imported T3 thread: historical items have run_id="" followed by newer local Run entities.
  const importedStore = new InMemoryStore();
  importedStore.insertOne(
    Message.create({
      id: "imp-1",
      run_id: "",
      seq: 0,
      role: "user",
      kind: "text",
      text: "Old imported question",
      created_at: "2026-12-11T12:00:00Z",
    }),
  );
  importedStore.insertOne(
    Message.create({
      id: "imp-2",
      run_id: "",
      seq: 1,
      role: "assistant",
      kind: "text",
      text: "Old imported answer",
      created_at: "2026-12-11T12:00:05Z",
    }),
  );
  importedStore.insertOne(
    Run.create({ id: "run-1", agent: "copilot", status: "done", created_at: "2026-12-20T12:12:35Z" }),
  );
  importedStore.insertOne(
    Message.create({
      id: "new-1",
      run_id: "run-1",
      seq: 2,
      role: "user",
      kind: "text",
      text: "New follow-up",
      created_at: "2026-12-20T12:12:32Z",
    }),
  );
  importedStore.insertOne(
    Message.create({
      id: "new-2",
      run_id: "run-1",
      seq: 3,
      role: "assistant",
      kind: "text",
      text: "Fresh reply",
      created_at: "2026-12-20T12:14:07Z",
    }),
  );

  const importedProjected = projectTrajectoryMessages(importedStore);
  assert.deepEqual(
    importedProjected.map((m) => m.parts[0]?.type === "text" && m.parts[0].text),
    ["Old imported question", "Old imported answer", "New follow-up", "Fresh reply"],
  );
  assert.equal(extractLatestAssistantText(importedStore), "Fresh reply");

  // 2. Forked T3 thread: inherited items reference a parent run_id with no local Run entity,
  //    and missing timestamps still fall back cleanly to seq order.
  const forkedStore = new InMemoryStore();
  forkedStore.insertOne(
    Message.create({
      id: "parent-1",
      run_id: "run:parent:1",
      seq: 0,
      role: "user",
      kind: "text",
      text: "Parent prompt",
      created_at: "",
    }),
  );
  forkedStore.insertOne(
    Message.create({
      id: "parent-2",
      run_id: "run:parent:1",
      seq: 1,
      role: "assistant",
      kind: "text",
      text: "Parent answer",
      created_at: "",
    }),
  );
  forkedStore.insertOne(
    Run.create({ id: "run:fork:1", agent: "copilot", status: "done", created_at: "2026-12-20T12:20:00Z" }),
  );
  forkedStore.insertOne(
    Message.create({
      id: "fork-1",
      run_id: "run:fork:1",
      seq: 2,
      role: "user",
      kind: "text",
      text: "Fork prompt",
      created_at: "2026-12-20T12:20:00Z",
    }),
  );
  forkedStore.insertOne(
    Message.create({
      id: "fork-2",
      run_id: "run:fork:1",
      seq: 3,
      role: "assistant",
      kind: "text",
      text: "Fork answer",
      created_at: "2026-12-20T12:20:10Z",
    }),
  );

  const forkedProjected = projectTrajectoryMessages(forkedStore);
  assert.deepEqual(
    forkedProjected.map((m) => m.parts[0]?.type === "text" && m.parts[0].text),
    ["Parent prompt", "Parent answer", "Fork prompt", "Fork answer"],
  );
  assert.equal(extractLatestAssistantText(forkedStore), "Fork answer");
});

