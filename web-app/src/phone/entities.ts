// Synced sivkit entities matching assistant/model/agent_control.py 1:1.
import { Entity, type EntityData, entityType } from "sivkit/model/Entity";

export const PHONE_COMMAND_ID = "phone-command";

export interface AgentSessionData extends EntityData {
  backend: string;
  external_id: string;
  title: string;
  status: string;
  provider: string;
  working_directory: string;
  modified_at: string;
  last_message: string;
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

export interface PhoneCommandData extends EntityData {
  seq: number;
  session_id: string;
  kind: string;
  text: string;
}

@entityType("PhoneCommand")
export class PhoneCommand extends Entity<PhoneCommandData> {
  constructor(data: Partial<PhoneCommandData> = {}) {
    super({
      id: data.id ?? PHONE_COMMAND_ID,
      parent_id: data.parent_id ?? "",
      seq: data.seq ?? 0,
      session_id: data.session_id ?? "",
      kind: data.kind ?? "",
      text: data.text ?? "",
    });
  }

  get seq(): number { return this._data.seq; }
  get session_id(): string { return this._data.session_id; }
  get kind(): string { return this._data.kind; }
  get text(): string { return this._data.text; }
}

export interface PermissionDecisionData extends EntityData {
  permission_id: string;
  decision: string;
  note: string;
}

@entityType("PermissionDecision")
export class PermissionDecision extends Entity<PermissionDecisionData> {
  constructor(data: Partial<PermissionDecisionData> = {}) {
    super({
      id: data.id ?? "",
      parent_id: data.parent_id ?? "",
      permission_id: data.permission_id ?? "",
      decision: data.decision ?? "",
      note: data.note ?? "",
    });
  }

  get permission_id(): string { return this._data.permission_id; }
  get decision(): string { return this._data.decision; }
  get note(): string { return this._data.note; }
}
