import type { Delta } from "sivkit/model/Delta";
import type { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import { AgentSession, PermissionDecision, PermissionRequest } from "./entities";
import {
  AgentSessionVS,
  PermissionRequestVS,
  type PhoneAppViewState,
} from "./viewState";

/** Incremental projection called by sivkit after every root action on the synced store. */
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
      const oldData = change.reverseComponent as { permission_id?: string };
      if (oldData.permission_id) state.decidedPermissionIds.delete(oldData.permission_id);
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
    } else if (entity instanceof PermissionDecision) {
      state.decidedPermissionIds.add(entity.permission_id);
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
  state.decidedPermissionIds.clear();

  for (const entity of store.find({})) {
    if (entity instanceof AgentSession) {
      state.sessionsById.set(entity.id, new AgentSessionVS(entity));
    } else if (entity instanceof PermissionRequest) {
      state.permissionsById.set(entity.id, new PermissionRequestVS(entity));
    } else if (entity instanceof PermissionDecision) {
      state.decidedPermissionIds.add(entity.permission_id);
    }
  }
}

export function clearProjectedPhoneStore(state: PhoneAppViewState): void {
  state.sessionsById.clear();
  state.permissionsById.clear();
  state.decidedPermissionIds.clear();
}
