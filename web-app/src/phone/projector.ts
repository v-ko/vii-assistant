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
  state.sessionsById.clear();
  state.permissionsById.clear();
  state.voiceRepliesById.clear();
  state.decidedPermissionIds.clear();
  state.agentSettings = null;

  for (const entity of store.find({})) {
    if (entity instanceof AgentSession) {
      state.sessionsById.set(entity.id, new AgentSessionVS(entity));
    } else if (entity instanceof PermissionRequest) {
      state.permissionsById.set(entity.id, new PermissionRequestVS(entity));
    } else if (entity instanceof VoiceReply) {
      state.voiceRepliesById.set(entity.id, new VoiceReplyVS(entity));
    } else if (entity instanceof AgentSettings) {
      state.agentSettings = new AgentSettingsVS(entity);
    }
  }
}

export function clearProjectedPhoneStore(state: PhoneAppViewState): void {
  state.sessionsById.clear();
  state.permissionsById.clear();
  state.voiceRepliesById.clear();
  state.decidedPermissionIds.clear();
  state.agentSettings = null;
}
