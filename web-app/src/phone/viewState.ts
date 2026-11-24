import {
  ObservableMap,
  ObservableSet,
  computed,
  makeObservable,
  observable,
} from "mobx";
import type { LinkStatus } from "sivkit/peers/peerLink";
import type { SignalingStatus } from "sivkit/peers/xmppSignaling";
import { assertInProjection, ProjectedViewState } from "sivkit/registries/Projection";
import type {
  AgentSession,
  AgentSessionData,
  PermissionRequest,
  PermissionRequestData,
} from "./entities";
import type { AudioDevices } from "./native";
import { loadPairing } from "./session";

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
  get title(): string { return this._data.title; }
  get status(): string { return this._data.status; }
  get working_directory(): string { return this._data.working_directory; }
  get modified_at(): string { return this._data.modified_at; }
  get last_message(): string { return this._data.last_message; }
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

export class PhoneAppViewState {
  // Projection-managed state (written only inside projector.ts)
  readonly sessionsById: ObservableMap<string, AgentSessionVS> = observable.map();
  readonly permissionsById: ObservableMap<string, PermissionRequestVS> = observable.map();
  readonly decidedPermissionIds: ObservableSet<string> = observable.set();

  // Action-managed connection & navigation state
  paired: boolean;
  synced = false;
  signalingStatus: SignalingStatus = "offline";
  linkStatus: LinkStatus = "offline";
  showSettings: boolean;
  selectedSessionId: string | null = null;
  lines: string[] = [];

  // Action-managed voice / call composer state
  prompt = "";
  partial = "";
  listening = false;
  speaking = false;
  voiceError = "";
  interruptWords: string[] = [];
  autoSpeak: boolean;
  audioDevices: AudioDevices | null = null;

  constructor(hasNativeVoice: boolean) {
    this.paired = Boolean(loadPairing());
    this.showSettings = !this.paired;
    this.autoSpeak = hasNativeVoice && localStorage.getItem("autoSpeak") !== "false";
    makeObservable(this, {
      sessionsById: observable,
      permissionsById: observable,
      decidedPermissionIds: observable,
      paired: observable,
      synced: observable,
      signalingStatus: observable,
      linkStatus: observable,
      showSettings: observable,
      selectedSessionId: observable,
      lines: observable,
      prompt: observable,
      partial: observable,
      listening: observable,
      speaking: observable,
      voiceError: observable,
      interruptWords: observable,
      autoSpeak: observable,
      audioDevices: observable,
      selectedSession: computed,
      pendingPermissions: computed,
      selectedPermissions: computed,
      sessionsByWorkspace: computed,
      draftText: computed,
      statusLabel: computed,
      dotClass: computed,
    });
  }

  get selectedSession(): AgentSessionVS | null {
    return this.selectedSessionId ? (this.sessionsById.get(this.selectedSessionId) ?? null) : null;
  }

  get pendingPermissions(): PermissionRequestVS[] {
    return Array.from(this.permissionsById.values()).filter((p) => p.status === "pending");
  }

  get selectedPermissions(): PermissionRequestVS[] {
    if (!this.selectedSessionId) return [];
    return this.pendingPermissions.filter((p) => p.session_id === this.selectedSessionId);
  }

  get sessionsByWorkspace(): [string, AgentSessionVS[]][] {
    const folders = new Map<string, AgentSessionVS[]>();
    const sorted = Array.from(this.sessionsById.values()).sort((a, b) =>
      b.modified_at.localeCompare(a.modified_at),
    );
    for (const session of sorted) {
      const key = session.working_directory || "Other";
      folders.set(key, [...(folders.get(key) ?? []), session]);
    }
    return [...folders].sort(([a], [b]) => a.localeCompare(b));
  }

  get draftText(): string {
    return [this.prompt.trim(), this.partial.trim()].filter(Boolean).join(" ");
  }

  get statusLabel(): string {
    if (this.synced) return "Synced";
    if (this.linkStatus !== "offline") return `Link ${this.linkStatus}`;
    if (this.signalingStatus !== "offline") return `XMPP ${this.signalingStatus}`;
    return this.paired ? "Offline" : "Not paired";
  }

  get dotClass(): string {
    if (this.synced) return "online";
    if (
      this.signalingStatus === "connecting" ||
      this.linkStatus === "connecting" ||
      this.linkStatus === "reconnecting"
    ) {
      return "connecting";
    }
    return "";
  }
}
