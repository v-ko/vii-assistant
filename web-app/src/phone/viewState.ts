import {
  ObservableMap,
  ObservableSet,
  computed,
  makeObservable,
  observable,
} from "mobx";
import type { LinkStatus } from "sivkit/peers/peerLink";
import type { SignalingStatus } from "sivkit/peers/xmppSignaling";
import {
  AgentSessionVS,
  AgentSettingsVS,
  PermissionRequestVS,
} from "../shared/entities";
import type { AudioDevices, MusicMode } from "./native";
import { loadPairing } from "./session";

export { AgentSessionVS, AgentSettingsVS, PermissionRequestVS };
export type { MusicMode };
export type SttMode = "desktop" | "local";
export interface LightboxImage {
  src: string;
  alt?: string;
}

function loadMusicMode(): MusicMode {
  const raw = localStorage.getItem("musicMode");
  return raw === "pause" || raw === "duck" || raw === "off" ? raw : "duck";
}

export class PhoneAppViewState {
  // Projection-managed state (written only inside projector.ts)
  readonly sessionsById: ObservableMap<string, AgentSessionVS> = observable.map();
  readonly permissionsById: ObservableMap<string, PermissionRequestVS> = observable.map();
  readonly decidedPermissionIds: ObservableSet<string> = observable.set();
  agentSettings: AgentSettingsVS | null = null;

  // Action-managed connection & navigation state
  paired: boolean;
  synced = false;
  rpcReady = false;
  rpcError = "";
  signalingStatus: SignalingStatus = "offline";
  linkStatus: LinkStatus = "offline";
  showSettings: boolean;
  showNewChat = false;
  showAttachTray = false;
  lightboxImage: LightboxImage | null = null;
  selectedSessionId: string | null = null;
  lines: string[] = [];

  // Action-managed voice / call composer state
  prompt = "";
  partial = "";
  startingDictation = false;
  listening = false;
  transcribing = false;
  sending = false;
  speaking = false;
  voiceError = "";
  interruptWords: string[] = [];
  autoSpeak: boolean;
  sttMode: SttMode;
  musicMode: MusicMode;
  audioDevices: AudioDevices | null = null;

  constructor(hasNativeVoice: boolean) {
    this.paired = Boolean(loadPairing());
    this.showSettings = !this.paired;
    this.autoSpeak = hasNativeVoice && localStorage.getItem("autoSpeak") !== "false";
    this.sttMode =
      hasNativeVoice && localStorage.getItem("sttMode") === "local" ? "local" : "desktop";
    this.musicMode = loadMusicMode();
    makeObservable(this, {
      sessionsById: observable,
      permissionsById: observable,
      decidedPermissionIds: observable,
      agentSettings: observable.ref,
      paired: observable,
      synced: observable,
      rpcReady: observable,
      rpcError: observable,
      signalingStatus: observable,
      linkStatus: observable,
      showSettings: observable,
      showNewChat: observable,
      showAttachTray: observable,
      lightboxImage: observable.ref,
      selectedSessionId: observable,
      lines: observable,
      prompt: observable,
      partial: observable,
      startingDictation: observable,
      listening: observable,
      transcribing: observable,
      sending: observable,
      speaking: observable,
      voiceError: observable,
      interruptWords: observable,
      autoSpeak: observable,
      sttMode: observable,
      musicMode: observable,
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
