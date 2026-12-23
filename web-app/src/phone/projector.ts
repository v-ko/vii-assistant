import type { Delta } from "sivkit/model/Delta";
import type { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import {
  AGENT_SETTINGS_ID,
  AgentSession,
  AgentSessionVS,
  AgentSettings,
  AgentSettingsVS,
  PermissionRequest,
  PermissionRequestVS,
  VoiceReply,
  VoiceReplyVS,
} from "../shared/entities";
import type { PhoneAppViewState } from "./viewState";

/** Incremental projection called by sivkit after every root action on the synced roster store. */
export function projectPhoneDelta(
  state: PhoneAppViewState,
  delta: Delta,
  store: InMemoryStore,
): void {
  for (const change of delta.changes()) {
    const id = change.entityId;
    if (change.isDelete()) {
      state.sessionsById.delete(id);
      state.permissionsById.delete(id);
      state.voiceRepliesById.delete(id);
      state.decidedPermissionIds.delete(id);
      if (id === AGENT_SETTINGS_ID) state.agentSettings = null;
      continue;
    }

    const entity = store.findOne({ id });
    if (entity instanceof AgentSession) {
      const existing = state.sessionsById.get(id);
      if (existing) existing.update(entity);
      else state.sessionsById.set(id, new AgentSessionVS(entity));
    } else if (entity instanceof PermissionRequest) {
      const existing = state.permissionsById.get(id);
      if (existing) existing.update(entity);
      else state.permissionsById.set(id, new PermissionRequestVS(entity));
    } else if (entity instanceof VoiceReply) {
      const existing = state.voiceRepliesById.get(id);
      if (existing) existing.update(entity);
      else state.voiceRepliesById.set(id, new VoiceReplyVS(entity));
    } else if (entity instanceof AgentSettings) {
      if (state.agentSettings) state.agentSettings.update(entity);
      else state.agentSettings = new AgentSettingsVS(entity);
    }
  }
}

/** Full-store projection after initial snapshot hydration (loadData does not emit deltas). */
export function projectFullPhoneStore(
  state: PhoneAppViewState,
  store: InMemoryStore,
): void {
  const seenSessions = new Set<string>();
  const seenPermissions = new Set<string>();
  const seenVoiceReplies = new Set<string>();
  let nextSettings: AgentSettings | null = null;

  for (const entity of store.find({})) {
    if (entity instanceof AgentSession) {
      seenSessions.add(entity.id);
      const existing = state.sessionsById.get(entity.id);
      if (existing) existing.update(entity);
      else state.sessionsById.set(entity.id, new AgentSessionVS(entity));
    } else if (entity instanceof PermissionRequest) {
      seenPermissions.add(entity.id);
      const existing = state.permissionsById.get(entity.id);
      if (existing) existing.update(entity);
      else state.permissionsById.set(entity.id, new PermissionRequestVS(entity));
    } else if (entity instanceof VoiceReply) {
      seenVoiceReplies.add(entity.id);
      const existing = state.voiceRepliesById.get(entity.id);
      if (existing) existing.update(entity);
      else state.voiceRepliesById.set(entity.id, new VoiceReplyVS(entity));
    } else if (entity instanceof AgentSettings) {
      nextSettings = entity;
    }
  }

  for (const id of Array.from(state.sessionsById.keys())) {
    if (!seenSessions.has(id)) state.sessionsById.delete(id);
  }
  for (const id of Array.from(state.permissionsById.keys())) {
    if (!seenPermissions.has(id)) {
      state.permissionsById.delete(id);
      state.decidedPermissionIds.delete(id);
    }
  }
  for (const id of Array.from(state.voiceRepliesById.keys())) {
    if (!seenVoiceReplies.has(id)) state.voiceRepliesById.delete(id);
  }
  if (nextSettings) {
    if (state.agentSettings) state.agentSettings.update(nextSettings);
    else state.agentSettings = new AgentSettingsVS(nextSettings);
  } else {
    state.agentSettings = null;
  }
}

export function clearProjectedPhoneStore(state: PhoneAppViewState): void {
  state.sessionsById.clear();
  state.permissionsById.clear();
  state.voiceRepliesById.clear();
  state.decidedPermissionIds.clear();
  state.agentSettings = null;
}
