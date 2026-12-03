// Flat relational sivkit trajectory entities matching assistant/model/trajectory.py 1:1.
// Constructors validate strict top-level keys (schema-on-write); use static `create()`
// factories when constructing new entities with defaults.
import { Entity, type EntityData, entityType, getEntityId } from "sivkit/model/Entity";

export type ScalarMetric = number | string | boolean | null;

export interface MediaRef {
  hash: string | null;
  path: string;
  mime: string;
  width: number | null;
  height: number | null;
  byte_size: number | null;
}

function assertExactKeys(
  typeName: string,
  data: object,
  expected: readonly string[],
): void {
  const keys = Object.keys(data);
  const keySet = new Set(keys);
  const expectedSet = new Set(expected);
  const missing = expected.filter((k) => !keySet.has(k));
  const unknown = keys.filter((k) => !expectedSet.has(k));
  if (missing.length > 0 || unknown.length > 0) {
    const parts: string[] = [];
    if (missing.length > 0) parts.push(`missing=${JSON.stringify(missing)}`);
    if (unknown.length > 0) parts.push(`unknown=${JSON.stringify(unknown)}`);
    throw new Error(
      `Entity dict for '${typeName}' does not match model fields (${parts.join(", ")})`,
    );
  }
}

export interface RequestData extends EntityData {
  status: string;
  cancel_requested: boolean;
  error: string | null;
  external_id: string | null;
  created_at: string;
}

const REQUEST_KEYS = [
  "id",
  "parent_id",
  "status",
  "cancel_requested",
  "error",
  "external_id",
  "created_at",
] as const;

@entityType("Request")
export class Request extends Entity<RequestData> {
  constructor(data: RequestData) {
    assertExactKeys("Request", data, REQUEST_KEYS);
    super({ ...data });
  }

  static create(data: Partial<RequestData> = {}): Request {
    return new Request({
      id: data.id ?? getEntityId(),
      parent_id: data.parent_id ?? "",
      status: data.status ?? "pending",
      cancel_requested: data.cancel_requested ?? false,
      error: data.error ?? null,
      external_id: data.external_id ?? null,
      created_at: data.created_at ?? "",
    });
  }

  get status(): string { return this._data.status; }
  get cancel_requested(): boolean { return this._data.cancel_requested; }
  get error(): string | null { return this._data.error; }
  get external_id(): string | null { return this._data.external_id; }
  get created_at(): string { return this._data.created_at; }
}

export interface RunData extends EntityData {
  request_id: string | null;
  parent_tool_call_id: string | null;
  mode: string | null;
  agent: string;
  model: string | null;
  status: string;
  metrics: Record<string, ScalarMetric> | null;
  created_at: string;
}

const RUN_KEYS = [
  "id",
  "parent_id",
  "request_id",
  "parent_tool_call_id",
  "mode",
  "agent",
  "model",
  "status",
  "metrics",
  "created_at",
] as const;

@entityType("Run")
export class Run extends Entity<RunData> {
  constructor(data: RunData) {
    assertExactKeys("Run", data, RUN_KEYS);
    super({ ...data });
  }

  static create(data: Partial<RunData> = {}): Run {
    return new Run({
      id: data.id ?? getEntityId(),
      parent_id: data.parent_id ?? "",
      request_id: data.request_id ?? null,
      parent_tool_call_id: data.parent_tool_call_id ?? null,
      mode: data.mode ?? null,
      agent: data.agent ?? "",
      model: data.model ?? null,
      status: data.status ?? "running",
      metrics: data.metrics ?? null,
      created_at: data.created_at ?? "",
    });
  }

  get request_id(): string | null { return this._data.request_id; }
  get parent_tool_call_id(): string | null { return this._data.parent_tool_call_id; }
  get mode(): string | null { return this._data.mode; }
  get agent(): string { return this._data.agent; }
  get model(): string | null { return this._data.model; }
  get status(): string { return this._data.status; }
  get metrics(): Record<string, ScalarMetric> | null { return this._data.metrics; }
  get created_at(): string { return this._data.created_at; }
}

export interface MessageData extends EntityData {
  run_id: string;
  seq: number;
  role: string;
  kind: string;
  text: string;
  attachments: MediaRef[];
  status: string;
  external_id: string | null;
  created_at: string;
}

const MESSAGE_KEYS = [
  "id",
  "parent_id",
  "run_id",
  "seq",
  "role",
  "kind",
  "text",
  "attachments",
  "status",
  "external_id",
  "created_at",
] as const;

@entityType("Message")
export class Message extends Entity<MessageData> {
  constructor(data: MessageData) {
    assertExactKeys("Message", data, MESSAGE_KEYS);
    super({ ...data });
  }

  static create(data: Partial<MessageData> = {}): Message {
    return new Message({
      id: data.id ?? getEntityId(),
      parent_id: data.parent_id ?? "",
      run_id: data.run_id ?? "",
      seq: data.seq ?? 0,
      role: data.role ?? "assistant",
      kind: data.kind ?? "text",
      text: data.text ?? "",
      attachments: data.attachments ?? [],
      status: data.status ?? "complete",
      external_id: data.external_id ?? null,
      created_at: data.created_at ?? "",
    });
  }

  get run_id(): string { return this._data.run_id; }
  get seq(): number { return this._data.seq; }
  get role(): string { return this._data.role; }
  get kind(): string { return this._data.kind; }
  get text(): string { return this._data.text; }
  get attachments(): MediaRef[] { return this._data.attachments; }
  get status(): string { return this._data.status; }
  get external_id(): string | null { return this._data.external_id; }
  get created_at(): string { return this._data.created_at; }
}

export interface ToolCallData extends EntityData {
  run_id: string;
  seq: number;
  call_id: string;
  name: string;
  arguments: string;
  executor: string;
  status: string;
  created_at: string;
}

const TOOL_CALL_KEYS = [
  "id",
  "parent_id",
  "run_id",
  "seq",
  "call_id",
  "name",
  "arguments",
  "executor",
  "status",
  "created_at",
] as const;

@entityType("ToolCall")
export class ToolCall extends Entity<ToolCallData> {
  constructor(data: ToolCallData) {
    assertExactKeys("ToolCall", data, TOOL_CALL_KEYS);
    super({ ...data });
  }

  static create(data: Partial<ToolCallData> = {}): ToolCall {
    return new ToolCall({
      id: data.id ?? getEntityId(),
      parent_id: data.parent_id ?? "",
      run_id: data.run_id ?? "",
      seq: data.seq ?? 0,
      call_id: data.call_id ?? "",
      name: data.name ?? "",
      arguments: data.arguments ?? "{}",
      executor: data.executor ?? "external",
      status: data.status ?? "pending",
      created_at: data.created_at ?? "",
    });
  }

  get run_id(): string { return this._data.run_id; }
  get seq(): number { return this._data.seq; }
  get call_id(): string { return this._data.call_id; }
  get name(): string { return this._data.name; }
  get arguments(): string { return this._data.arguments; }
  get executor(): string { return this._data.executor; }
  get status(): string { return this._data.status; }
  get created_at(): string { return this._data.created_at; }
}

export interface ToolResultData extends EntityData {
  run_id: string;
  seq: number;
  call_id: string;
  is_error: boolean;
  text: string;
  attachments: MediaRef[];
  created_at: string;
}

const TOOL_RESULT_KEYS = [
  "id",
  "parent_id",
  "run_id",
  "seq",
  "call_id",
  "is_error",
  "text",
  "attachments",
  "created_at",
] as const;

@entityType("ToolResult")
export class ToolResult extends Entity<ToolResultData> {
  constructor(data: ToolResultData) {
    assertExactKeys("ToolResult", data, TOOL_RESULT_KEYS);
    super({ ...data });
  }

  static create(data: Partial<ToolResultData> = {}): ToolResult {
    return new ToolResult({
      id: data.id ?? getEntityId(),
      parent_id: data.parent_id ?? "",
      run_id: data.run_id ?? "",
      seq: data.seq ?? 0,
      call_id: data.call_id ?? "",
      is_error: data.is_error ?? false,
      text: data.text ?? "",
      attachments: data.attachments ?? [],
      created_at: data.created_at ?? "",
    });
  }

  get run_id(): string { return this._data.run_id; }
  get seq(): number { return this._data.seq; }
  get call_id(): string { return this._data.call_id; }
  get is_error(): boolean { return this._data.is_error; }
  get text(): string { return this._data.text; }
  get attachments(): MediaRef[] { return this._data.attachments; }
  get created_at(): string { return this._data.created_at; }
}

export interface ReviewData extends EntityData {
  target_id: string;
  verdict: string;
  correction: string | null;
  reward: number | null;
  created_at: string;
}

const REVIEW_KEYS = [
  "id",
  "parent_id",
  "target_id",
  "verdict",
  "correction",
  "reward",
  "created_at",
] as const;

@entityType("Review")
export class Review extends Entity<ReviewData> {
  constructor(data: ReviewData) {
    assertExactKeys("Review", data, REVIEW_KEYS);
    super({ ...data });
  }

  static create(data: Partial<ReviewData> = {}): Review {
    return new Review({
      id: data.id ?? getEntityId(),
      parent_id: data.parent_id ?? "",
      target_id: data.target_id ?? "",
      verdict: data.verdict ?? "pending",
      correction: data.correction ?? null,
      reward: data.reward ?? null,
      created_at: data.created_at ?? "",
    });
  }

  get target_id(): string { return this._data.target_id; }
  get verdict(): string { return this._data.verdict; }
  get correction(): string | null { return this._data.correction; }
  get reward(): number | null { return this._data.reward; }
  get created_at(): string { return this._data.created_at; }
}
