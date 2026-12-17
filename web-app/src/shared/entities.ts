// Shared synced sivkit roster entities matching assistant/model/agent_control.py 1:1.
import { makeObservable, observable } from "mobx";
import { Entity, type EntityData, entityType } from "sivkit/model/Entity";
import { assertInProjection, ProjectedViewState } from "sivkit/registries/Projection";

export interface AgentSessionData extends EntityData {
  backend: string;
  external_id: string;
  title: string;
  status: string;
  provider: string;
  working_directory: string;
  modified_at: string;
  last_message: string;
  can_prompt: boolean;
  can_cancel: boolean;
  can_approve: boolean;
  has_history: boolean;
  pinned: boolean;
  settled: boolean;
  snoozed: boolean;
  unread: boolean;
  is_subagent: boolean;
}

@entityType("AgentSession")
export class AgentSession extends Entity<AgentSessionData> {
  constructor(data: Partial<AgentSessionData> = {}) {
    super({
      id: data.id ?? "",
      parent_id: data.parent_id ?? "",
      backend: data.backend ?? "",
      external_id: data.external_id ?? "",
      title: data.title ?? "",
      status: data.status ?? "idle",
      provider: data.provider ?? "",
      working_directory: data.working_directory ?? "",
      modified_at: data.modified_at ?? "",
      last_message: data.last_message ?? "",
      can_prompt: data.can_prompt ?? true,
      can_cancel: data.can_cancel ?? true,
      can_approve: data.can_approve ?? true,
      has_history: data.has_history ?? false,
      pinned: data.pinned ?? false,
      settled: data.settled ?? false,
      snoozed: data.snoozed ?? false,
      unread: data.unread ?? false,
      is_subagent: data.is_subagent ?? false,
    });
  }

  get backend(): string { return this._data.backend; }
  get external_id(): string { return this._data.external_id; }
  get title(): string { return this._data.title; }
  get status(): string { return this._data.status; }
  get provider(): string { return this._data.provider; }
  get working_directory(): string { return this._data.working_directory; }
  get modified_at(): string { return this._data.modified_at; }
  get last_message(): string { return this._data.last_message; }
  get can_prompt(): boolean { return this._data.can_prompt; }
  get can_cancel(): boolean { return this._data.can_cancel; }
  get can_approve(): boolean { return this._data.can_approve; }
  get has_history(): boolean { return this._data.has_history; }
  get pinned(): boolean { return this._data.pinned; }
  get settled(): boolean { return this._data.settled; }
  get snoozed(): boolean { return this._data.snoozed; }
  get unread(): boolean { return this._data.unread; }
  get is_subagent(): boolean { return this._data.is_subagent; }
}

export interface PermissionRequestData extends EntityData {
  session_id: string;
  request_id: string;
  action_summary: string;
  status: string;
  created_at: string;
}

@entityType("PermissionRequest")
export class PermissionRequest extends Entity<PermissionRequestData> {
  constructor(data: Partial<PermissionRequestData> = {}) {
    super({
      id: data.id ?? "",
      parent_id: data.parent_id ?? "",
      session_id: data.session_id ?? "",
      request_id: data.request_id ?? "",
      action_summary: data.action_summary ?? "",
      status: data.status ?? "pending",
      created_at: data.created_at ?? "",
    });
  }

  get session_id(): string { return this._data.session_id; }
  get request_id(): string { return this._data.request_id; }
  get action_summary(): string { return this._data.action_summary; }
  get status(): string { return this._data.status; }
  get created_at(): string { return this._data.created_at; }
}

export class AgentSessionVS extends ProjectedViewState {
  _data: AgentSessionData;

  constructor(entity: AgentSession) {
    super();
    this._data = entity.data();
    makeObservable(this, { _data: observable });
  }

  update(entity: AgentSession): void {
    assertInProjection();
    this._data = entity.data();
  }

  get id(): string { return this._data.id; }
  get backend(): string { return this._data.backend; }
  get external_id(): string { return this._data.external_id; }
  get title(): string { return this._data.title; }
  get status(): string { return this._data.status; }
  get provider(): string { return this._data.provider; }
  get working_directory(): string { return this._data.working_directory; }
  get modified_at(): string { return this._data.modified_at; }
  get last_message(): string { return this._data.last_message; }
  get can_prompt(): boolean { return this._data.can_prompt; }
  get can_cancel(): boolean { return this._data.can_cancel; }
  get can_approve(): boolean { return this._data.can_approve; }
  get has_history(): boolean { return this._data.has_history; }
  get pinned(): boolean { return this._data.pinned; }
  get settled(): boolean { return this._data.settled; }
  get snoozed(): boolean { return this._data.snoozed; }
  get unread(): boolean { return this._data.unread; }
  get is_subagent(): boolean { return this._data.is_subagent; }
}

export class PermissionRequestVS extends ProjectedViewState {
  _data: PermissionRequestData;

  constructor(entity: PermissionRequest) {
    super();
    this._data = entity.data();
    makeObservable(this, { _data: observable });
  }

  update(entity: PermissionRequest): void {
    assertInProjection();
    this._data = entity.data();
  }

  get id(): string { return this._data.id; }
  get session_id(): string { return this._data.session_id; }
  get action_summary(): string { return this._data.action_summary; }
  get status(): string { return this._data.status; }
}

export const AGENT_SETTINGS_ID = "agent-settings";

export interface EffortOptionValue {
  id: string;
  label: string;
  isDefault?: boolean;
}

export interface EffortOptionDescriptor {
  id: string;
  label: string;
  defaultValue: string;
  values: EffortOptionValue[];
}

export interface CatalogModel {
  slug: string;
  name: string;
  effort: EffortOptionDescriptor | null;
}

export interface CatalogProvider {
  id: string;
  name: string;
  driver: string;
  status: string;
  models: CatalogModel[];
}

export interface CatalogProject {
  id: string;
  title: string;
  workspaceRoot: string;
}

export interface CatalogBackend {
  name: string;
  label: string;
  providers: CatalogProvider[];
  projects: CatalogProject[];
}

export interface AgentCatalog {
  backends: CatalogBackend[];
}

export function parseAgentCatalog(raw: string): AgentCatalog {
  if (!raw) return { backends: [] };
  try {
    const parsed = JSON.parse(raw);
    if (parsed && Array.isArray(parsed.backends)) {
      return { backends: parsed.backends as CatalogBackend[] };
    }
  } catch {
    // Fall back to empty catalog on malformed JSON.
  }
  return { backends: [] };
}

export interface AgentSettingsData extends EntityData {
  default_backend: string;
  default_provider: string;
  default_model: string;
  default_effort_option_id: string;
  default_effort: string;
  default_workspace: string;
  catalog_json: string;
}

@entityType("AgentSettings")
export class AgentSettings extends Entity<AgentSettingsData> {
  constructor(data: Partial<AgentSettingsData> = {}) {
    super({
      id: data.id ?? AGENT_SETTINGS_ID,
      parent_id: data.parent_id ?? "",
      default_backend: data.default_backend ?? "",
      default_provider: data.default_provider ?? "",
      default_model: data.default_model ?? "",
      default_effort_option_id: data.default_effort_option_id ?? "",
      default_effort: data.default_effort ?? "",
      default_workspace: data.default_workspace ?? "",
      catalog_json: data.catalog_json ?? "{}",
    });
  }

  get default_backend(): string { return this._data.default_backend; }
  get default_provider(): string { return this._data.default_provider; }
  get default_model(): string { return this._data.default_model; }
  get default_effort_option_id(): string { return this._data.default_effort_option_id; }
  get default_effort(): string { return this._data.default_effort; }
  get default_workspace(): string { return this._data.default_workspace; }
  get catalog_json(): string { return this._data.catalog_json; }
}

export class AgentSettingsVS extends ProjectedViewState {
  _data: AgentSettingsData;

  constructor(entity: AgentSettings) {
    super();
    this._data = entity.data();
    makeObservable(this, { _data: observable });
  }

  update(entity: AgentSettings): void {
    assertInProjection();
    this._data = entity.data();
  }

  get id(): string { return this._data.id; }
  get default_backend(): string { return this._data.default_backend; }
  get default_provider(): string { return this._data.default_provider; }
  get default_model(): string { return this._data.default_model; }
  get default_effort_option_id(): string { return this._data.default_effort_option_id; }
  get default_effort(): string { return this._data.default_effort; }
  get default_workspace(): string { return this._data.default_workspace; }
  get catalog_json(): string { return this._data.catalog_json; }
  get catalog(): AgentCatalog { return parseAgentCatalog(this._data.catalog_json); }
}

export interface VoiceWordTiming {
  word: string;
  start_ms: number;
  end_ms: number;
}

export interface VoiceAudioChunk {
  index: number;
  audio_path: string;
  duration_ms: number;
  offset_ms: number;
}

export function parseAudioChunks(raw: string): VoiceAudioChunk[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const out: VoiceAudioChunk[] = [];
    for (const item of parsed) {
      if (item && typeof item === "object" && typeof item.audio_path === "string" && item.audio_path) {
        out.push({
          index: Number.isFinite(item.index) ? Math.max(0, Math.floor(Number(item.index))) : out.length,
          audio_path: item.audio_path,
          duration_ms: Number.isFinite(item.duration_ms) ? Math.max(0, Number(item.duration_ms)) : 0,
          offset_ms: Number.isFinite(item.offset_ms) ? Math.max(0, Number(item.offset_ms)) : 0,
        });
      }
    }
    return out.sort((a, b) => a.index - b.index);
  } catch {
    return [];
  }
}

export function parseWordTimings(raw: string): VoiceWordTiming[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const out: VoiceWordTiming[] = [];
    for (const item of parsed) {
      if (item && typeof item === "object" && typeof item.word === "string" && item.word) {
        out.push({
          word: item.word,
          start_ms: Number.isFinite(item.start_ms) ? Math.max(0, Number(item.start_ms)) : 0,
          end_ms: Number.isFinite(item.end_ms) ? Math.max(0, Number(item.end_ms)) : 0,
        });
      }
    }
    return out;
  } catch {
    return [];
  }
}

export interface VoiceReplyData extends EntityData {
  session_id: string;
  summary: string;
  speech: string;
  audio_path: string;
  audio_mime: string;
  sample_rate: number;
  duration_ms: number;
  word_timings_json: string;
  chunks_json: string;
  status: string;
  heard_char_offset: number;
  played: boolean;
  created_at: string;
}

@entityType("VoiceReply")
export class VoiceReply extends Entity<VoiceReplyData> {
  constructor(data: Partial<VoiceReplyData> = {}) {
    super({
      id: data.id ?? "",
      parent_id: data.parent_id ?? "",
      session_id: data.session_id ?? "",
      summary: data.summary ?? "",
      speech: data.speech ?? "",
      audio_path: data.audio_path ?? "",
      audio_mime: data.audio_mime ?? "",
      sample_rate: data.sample_rate ?? 24000,
      duration_ms: data.duration_ms ?? 0,
      word_timings_json: data.word_timings_json ?? "[]",
      chunks_json: data.chunks_json ?? "[]",
      status: data.status ?? "ready",
      heard_char_offset: data.heard_char_offset ?? 0,
      played: data.played ?? false,
      created_at: data.created_at ?? "",
    });
  }

  get session_id(): string { return this._data.session_id; }
  get summary(): string { return this._data.summary; }
  get speech(): string { return this._data.speech; }
  get audio_path(): string { return this._data.audio_path; }
  get audio_mime(): string { return this._data.audio_mime; }
  get sample_rate(): number { return this._data.sample_rate; }
  get duration_ms(): number { return this._data.duration_ms; }
  get word_timings_json(): string { return this._data.word_timings_json; }
  get chunks_json(): string { return this._data.chunks_json; }
  get status(): string { return this._data.status; }
  get heard_char_offset(): number { return this._data.heard_char_offset; }
  get played(): boolean { return this._data.played; }
  get created_at(): string { return this._data.created_at; }
}

export class VoiceReplyVS extends ProjectedViewState {
  _data: VoiceReplyData;

  constructor(entity: VoiceReply) {
    super();
    this._data = entity.data();
    makeObservable(this, { _data: observable });
  }

  update(entity: VoiceReply): void {
    assertInProjection();
    this._data = entity.data();
  }

  get id(): string { return this._data.id; }
  get session_id(): string { return this._data.session_id; }
  get summary(): string { return this._data.summary; }
  get speech(): string { return this._data.speech; }
  get audio_path(): string { return this._data.audio_path; }
  get audio_mime(): string { return this._data.audio_mime; }
  get sample_rate(): number { return this._data.sample_rate; }
  get duration_ms(): number { return this._data.duration_ms; }
  get word_timings_json(): string { return this._data.word_timings_json; }
  get wordTimings(): VoiceWordTiming[] { return parseWordTimings(this._data.word_timings_json); }
  get chunks_json(): string { return this._data.chunks_json; }
  get chunks(): VoiceAudioChunk[] { return parseAudioChunks(this._data.chunks_json); }
  get status(): string { return this._data.status; }
  get heard_char_offset(): number { return this._data.heard_char_offset; }
  get played(): boolean { return this._data.played; }
  get created_at(): string { return this._data.created_at; }
}
