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
  VoiceReplyVS,
} from "../shared/entities";
import type { AudioDevices, MusicMode } from "./native";
import type { PendingDictationSummary } from "./pendingDictationStore";

export { AgentSessionVS, AgentSettingsVS, PermissionRequestVS, VoiceReplyVS };
export type { MusicMode, PendingDictationSummary };
export type SttMode = "desktop" | "local";
export interface LightboxImage {
  src: string;
  alt?: string;
}

export function joinDraftText(base: string, addition: string): string {
  const trimmedAddition = addition.trim();
  if (!trimmedAddition) return base;
  if (!base.trim()) return trimmedAddition;
  return /\s$/.test(base) ? `${base}${trimmedAddition}` : `${base} ${trimmedAddition}`;
}

export const MIN_VOICE_SPEED = 0.75;
export const MAX_VOICE_SPEED = 2.0;
export const DEFAULT_VOICE_SPEED = 1.0;
export const VOICE_SPEED_STEP = 0.05;

export function clampVoiceSpeed(raw: number): number {
  if (!Number.isFinite(raw)) return DEFAULT_VOICE_SPEED;
  const stepped = Math.round(raw / VOICE_SPEED_STEP) * VOICE_SPEED_STEP;
  return Math.min(MAX_VOICE_SPEED, Math.max(MIN_VOICE_SPEED, Math.round(stepped * 100) / 100));
}

function loadMusicMode(): MusicMode {
  const raw = localStorage.getItem("musicMode");
  return raw === "pause" || raw === "duck" || raw === "off" ? raw : "duck";
}

function loadReplyMusicMode(): MusicMode {
  const raw = localStorage.getItem("replyMusicMode");
  return raw === "pause" || raw === "duck" || raw === "off" ? raw : "pause";
}

function loadVoiceSpeed(): number {
  const raw = localStorage.getItem("voiceSpeed");
  if (!raw) return DEFAULT_VOICE_SPEED;
  return clampVoiceSpeed(Number(raw));
}

export class PhoneAppViewState {
  // Projection-managed state (written only inside projector.ts)
  readonly sessionsById: ObservableMap<string, AgentSessionVS> = observable.map();
  readonly permissionsById: ObservableMap<string, PermissionRequestVS> = observable.map();
  readonly voiceRepliesById: ObservableMap<string, VoiceReplyVS> = observable.map();
  readonly decidedPermissionIds: ObservableSet<string> = observable.set();
  agentSettings: AgentSettingsVS | null = null;

  // Action-managed connection & navigation state
  paired: boolean;
  synced = false;
  rpcReady = false;
  rpcError = "";
  rejectionError = "";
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
  offlineRecording = false;
  transcribing = false;
  sending = false;
  speaking = false;
  activePlaybackReplyId: string | null = null;
  activePlaybackSessionId: string | null = null;
  voiceError = "";
  interruptedTail = "";
  pendingDictations: PendingDictationSummary[] = [];
  readonly bufferedDraftsBySession: ObservableMap<string, string> = observable.map();
  autoSpeak: boolean;
  voiceSpeed: number;
  sttMode: SttMode;
  musicMode: MusicMode;
  replyMusicMode: MusicMode;
  volumeKeysEnabled: boolean;
  earconsEnabled: boolean;
  workingFeedbackEnabled: boolean;
  audioDevices: AudioDevices | null = null;

  constructor(hasNativeVoice: boolean, paired = false) {
    this.paired = paired;
    this.showSettings = !this.paired;
    this.autoSpeak = localStorage.getItem("autoSpeak") !== "false";
    this.voiceSpeed = loadVoiceSpeed();
    this.sttMode =
      hasNativeVoice && localStorage.getItem("sttMode") === "local" ? "local" : "desktop";
    this.musicMode = loadMusicMode();
    this.replyMusicMode = loadReplyMusicMode();
    this.volumeKeysEnabled = localStorage.getItem("volumeKeysEnabled") !== "false";
    this.earconsEnabled = localStorage.getItem("earconsEnabled") !== "false";
    this.workingFeedbackEnabled = localStorage.getItem("workingFeedbackEnabled") !== "false";
    makeObservable(this, {
      sessionsById: observable,
      permissionsById: observable,
      voiceRepliesById: observable,
      decidedPermissionIds: observable,
      agentSettings: observable.ref,
      paired: observable,
      synced: observable,
      rpcReady: observable,
      rpcError: observable,
      rejectionError: observable,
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
      offlineRecording: observable,
      transcribing: observable,
      sending: observable,
      speaking: observable,
      activePlaybackReplyId: observable,
      activePlaybackSessionId: observable,
      voiceError: observable,
      interruptedTail: observable,
      pendingDictations: observable.ref,
      bufferedDraftsBySession: observable,
      autoSpeak: observable,
      voiceSpeed: observable,
      sttMode: observable,
      musicMode: observable,
      replyMusicMode: observable,
      volumeKeysEnabled: observable,
      earconsEnabled: observable,
      workingFeedbackEnabled: observable,
      audioDevices: observable,
      selectedSession: computed,
      pendingPermissions: computed,
      selectedPermissions: computed,
      unplayedVoiceCountsBySession: computed,
      sessionsByWorkspace: computed,
      composerText: computed,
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

  get unplayedVoiceCountsBySession(): Map<string, number> {
    const counts = new Map<string, number>();
    for (const reply of this.voiceRepliesById.values()) {
      if (!reply.played) {
        counts.set(reply.session_id, (counts.get(reply.session_id) ?? 0) + 1);
      }
    }
    return counts;
  }

  voiceRepliesForSession(sessionId: string): VoiceReplyVS[] {
    return Array.from(this.voiceRepliesById.values())
      .filter((r) => r.session_id === sessionId)
      .sort((a, b) => a.created_at.localeCompare(b.created_at));
  }

  pendingDictationsForSession(sessionId: string): PendingDictationSummary[] {
    return this.pendingDictations.filter((item) => item.sessionId === sessionId);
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

  get composerText(): string {
    return joinDraftText(this.prompt, this.partial);
  }

  get draftText(): string {
    return this.composerText.trim();
  }

  get statusLabel(): string {
    if (this.synced) return "Synced";
    if (this.rejectionError) return "Rejected";
    if (this.linkStatus !== "offline") return `Link ${this.linkStatus}`;
    if (this.signalingStatus !== "offline") return `XMPP ${this.signalingStatus}`;
    return this.paired ? "Offline" : "Not paired";
  }

  get dotClass(): string {
    if (this.synced) return "online";
    if (this.rejectionError) return "error";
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
