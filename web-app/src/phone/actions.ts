import type { LinkStatus } from "sivkit/peers/peerLink";
import type { SignalingStatus } from "sivkit/peers/xmppSignaling";
import { action } from "sivkit/registries/Action";
import type { InMemoryStore } from "sivkit/storage/domain-store/InMemoryStore";
import {
  PHONE_COMMAND_ID,
  PermissionDecision,
  PhoneCommand,
} from "./entities";
import type { AudioDevices } from "./native";
import type { PhoneAppViewState } from "./viewState";

class PhoneActions {
  // --- Connection & navigation ---------------------------------------------

  @action
  appendLog(state: PhoneAppViewState, line: string): void {
    state.lines = [...state.lines.slice(-80), line];
  }

  @action
  setSignalingStatus(state: PhoneAppViewState, status: SignalingStatus): void {
    state.signalingStatus = status;
  }

  @action
  setLinkStatus(state: PhoneAppViewState, status: LinkStatus): void {
    state.linkStatus = status;
  }

  @action
  setPaired(state: PhoneAppViewState, paired: boolean): void {
    state.paired = paired;
  }

  @action
  setSynced(state: PhoneAppViewState, synced: boolean): void {
    state.synced = synced;
  }

  @action
  setShowSettings(state: PhoneAppViewState, show: boolean): void {
    state.showSettings = show;
  }

  @action
  selectSession(state: PhoneAppViewState, sessionId: string | null): void {
    state.selectedSessionId = sessionId;
    state.prompt = "";
    state.partial = "";
    state.listening = false;
    state.speaking = false;
    state.voiceError = "";
    state.interruptWords = [];
  }

  @action
  resetForForget(state: PhoneAppViewState): void {
    state.paired = false;
    state.synced = false;
    state.signalingStatus = "offline";
    state.linkStatus = "offline";
    state.selectedSessionId = null;
    state.lines = [];
    state.prompt = "";
    state.partial = "";
    state.listening = false;
    state.speaking = false;
    state.voiceError = "";
    state.interruptWords = [];
  }

  // --- Voice / composer state ----------------------------------------------

  @action
  setPrompt(state: PhoneAppViewState, text: string): void {
    state.prompt = text;
    state.partial = "";
  }

  @action
  setPartial(state: PhoneAppViewState, text: string): void {
    state.partial = text;
  }

  @action
  appendSttResult(state: PhoneAppViewState, text: string): void {
    state.partial = "";
    if (!text) return;
    state.prompt = state.prompt.trim() ? `${state.prompt.trim()} ${text}` : text;
  }

  @action
  setSttState(state: PhoneAppViewState, listening: boolean, error?: string): void {
    state.listening = listening;
    if (error) state.voiceError = error;
  }

  @action
  setSpeaking(state: PhoneAppViewState, speaking: boolean): void {
    state.speaking = speaking;
  }

  @action
  setVoiceError(state: PhoneAppViewState, error: string): void {
    state.voiceError = error;
  }

  @action
  setInterruptWords(state: PhoneAppViewState, words: string[]): void {
    state.interruptWords = words;
  }

  @action
  pauseListening(state: PhoneAppViewState): void {
    const partial = state.partial.trim();
    if (partial) {
      state.prompt = state.prompt.trim() ? `${state.prompt.trim()} ${partial}` : partial;
    }
    state.partial = "";
    state.listening = false;
  }

  @action
  clearDraft(state: PhoneAppViewState): void {
    state.listening = false;
    state.prompt = "";
    state.partial = "";
    state.voiceError = "";
  }

  @action
  afterSend(state: PhoneAppViewState): void {
    state.listening = false;
    state.prompt = "";
    state.partial = "";
    state.interruptWords = [];
    state.voiceError = "";
  }

  @action
  setAutoSpeak(state: PhoneAppViewState, enabled: boolean): void {
    state.autoSpeak = enabled;
    localStorage.setItem("autoSpeak", String(enabled));
  }

  @action
  setAudioDevices(state: PhoneAppViewState, devices: AudioDevices | null): void {
    state.audioDevices = devices;
  }

  // --- Store mutations (phone-owned entities) ------------------------------

  @action
  writePhoneCommand(
    store: InMemoryStore,
    seq: number,
    sessionId: string,
    kind: "prompt" | "cancel",
    text: string,
  ): void {
    const cmd = new PhoneCommand({
      id: PHONE_COMMAND_ID,
      seq,
      session_id: sessionId,
      kind,
      text,
    });
    if (store.findOne({ id: PHONE_COMMAND_ID })) {
      store.updateOne(cmd);
    } else {
      store.insertOne(cmd);
    }
  }

  @action
  writePermissionDecision(
    store: InMemoryStore,
    permissionId: string,
    decision: "approve" | "deny",
    note: string,
  ): void {
    const id = `decision:${permissionId}`;
    const entity = new PermissionDecision({
      id,
      permission_id: permissionId,
      decision,
      note: note.trim(),
    });
    if (store.findOne({ id })) {
      store.updateOne(entity);
    } else {
      store.insertOne(entity);
    }
  }
}

export const phoneActions = new PhoneActions();
