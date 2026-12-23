import type { LinkStatus } from "sivkit/peers/peerLink";
import type { SignalingStatus } from "sivkit/peers/xmppSignaling";
import { action } from "sivkit/registries/Action";
import type { AudioDevices, MusicMode } from "./native";
import {
  clampVoiceSpeed,
  joinDraftText,
  type LightboxImage,
  type PendingDictationSummary,
  type PhoneAppViewState,
  type SttMode,
} from "./viewState";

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
    if (synced) state.rejectionError = "";
  }

  @action
  setRpcReady(state: PhoneAppViewState, ready: boolean): void {
    state.rpcReady = ready;
  }

  @action
  setRpcError(state: PhoneAppViewState, error: string): void {
    state.rpcError = error;
  }

  @action
  setRejectionError(state: PhoneAppViewState, error: string): void {
    state.rejectionError = error;
  }

  @action
  markPermissionDecided(state: PhoneAppViewState, permissionId: string): void {
    state.decidedPermissionIds.add(permissionId);
  }

  @action
  unmarkPermissionDecided(state: PhoneAppViewState, permissionId: string): void {
    state.decidedPermissionIds.delete(permissionId);
  }

  @action
  setShowSettings(state: PhoneAppViewState, show: boolean): void {
    state.showSettings = show;
    if (show) state.showNewChat = false;
  }

  @action
  setShowNewChat(state: PhoneAppViewState, show: boolean): void {
    state.showNewChat = show;
    if (show) state.showSettings = false;
  }

  @action
  setShowAttachTray(state: PhoneAppViewState, show: boolean): void {
    state.showAttachTray = show;
  }

  @action
  openLightbox(state: PhoneAppViewState, image: LightboxImage): void {
    state.lightboxImage = image;
    state.showAttachTray = false;
  }

  @action
  closeLightbox(state: PhoneAppViewState): void {
    state.lightboxImage = null;
  }

  @action
  selectSession(state: PhoneAppViewState, sessionId: string | null): void {
    state.selectedSessionId = sessionId;
    if (sessionId) state.showNewChat = false;
    state.showAttachTray = false;
    state.lightboxImage = null;
    const buffered = sessionId ? (state.bufferedDraftsBySession.get(sessionId) ?? "") : "";
    if (sessionId && buffered) {
      state.bufferedDraftsBySession.delete(sessionId);
    }
    state.prompt = buffered;
    state.partial = "";
    state.startingDictation = false;
    state.listening = false;
    state.offlineRecording = false;
    state.transcribing = false;
    state.sending = false;
    state.voiceError = "";
    state.interruptedTail = "";
  }

  @action
  resetForForget(state: PhoneAppViewState): void {
    state.paired = false;
    state.synced = false;
    state.rejectionError = "";
    state.signalingStatus = "offline";
    state.linkStatus = "offline";
    state.selectedSessionId = null;
    state.showAttachTray = false;
    state.lightboxImage = null;
    state.lines = [];
    state.prompt = "";
    state.partial = "";
    state.startingDictation = false;
    state.listening = false;
    state.offlineRecording = false;
    state.transcribing = false;
    state.sending = false;
    state.speaking = false;
    state.activePlaybackReplyId = null;
    state.activePlaybackSessionId = null;
    state.voiceError = "";
    state.interruptedTail = "";
    state.pendingDictations = [];
    state.bufferedDraftsBySession.clear();
  }

  // --- Voice / composer state ----------------------------------------------

  @action
  setPrompt(state: PhoneAppViewState, text: string): void {
    state.prompt = text;
  }

  @action
  setPartial(state: PhoneAppViewState, text: string): void {
    state.partial = text;
  }

  @action
  appendSttResult(state: PhoneAppViewState, text: string): void {
    state.partial = "";
    const trimmed = text.trim();
    if (!trimmed) return;
    state.prompt = joinDraftText(state.prompt, trimmed);
  }

  @action
  setSttState(state: PhoneAppViewState, listening: boolean, error?: string): void {
    if (!listening) {
      if (state.partial.trim()) {
        state.prompt = joinDraftText(state.prompt, state.partial);
      }
      state.partial = "";
      state.offlineRecording = false;
    }
    state.listening = listening;
    if (error !== undefined) state.voiceError = error;
  }

  @action
  setOfflineRecording(state: PhoneAppViewState, offline: boolean): void {
    state.offlineRecording = offline;
    if (offline) {
      // Discard incomplete live partial; the complete local audio blob will replace it.
      state.partial = "";
    }
  }

  @action
  setPendingDictations(state: PhoneAppViewState, items: PendingDictationSummary[]): void {
    state.pendingDictations = items;
  }

  @action
  appendDraftForSession(state: PhoneAppViewState, sessionId: string, text: string): void {
    const trimmed = text.trim();
    if (!trimmed) return;
    if (state.selectedSessionId === sessionId) {
      state.prompt = joinDraftText(state.prompt, trimmed);
    } else {
      const existing = state.bufferedDraftsBySession.get(sessionId) ?? "";
      state.bufferedDraftsBySession.set(sessionId, joinDraftText(existing, trimmed));
    }
  }

  @action
  setStartingDictation(state: PhoneAppViewState, starting: boolean): void {
    state.startingDictation = starting;
  }

  @action
  setTranscribing(state: PhoneAppViewState, transcribing: boolean): void {
    state.transcribing = transcribing;
  }

  @action
  setSending(state: PhoneAppViewState, sending: boolean): void {
    state.sending = sending;
  }

  @action
  setSttMode(state: PhoneAppViewState, mode: SttMode): void {
    state.sttMode = mode;
    localStorage.setItem("sttMode", mode);
  }

  @action
  setMusicMode(state: PhoneAppViewState, mode: MusicMode): void {
    state.musicMode = mode;
    localStorage.setItem("musicMode", mode);
  }

  @action
  setReplyMusicMode(state: PhoneAppViewState, mode: MusicMode): void {
    state.replyMusicMode = mode;
    localStorage.setItem("replyMusicMode", mode);
  }

  @action
  setVolumeKeysEnabled(state: PhoneAppViewState, enabled: boolean): void {
    state.volumeKeysEnabled = enabled;
    localStorage.setItem("volumeKeysEnabled", String(enabled));
  }

  @action
  setEarconsEnabled(state: PhoneAppViewState, enabled: boolean): void {
    state.earconsEnabled = enabled;
    localStorage.setItem("earconsEnabled", String(enabled));
  }

  @action
  setWorkingFeedbackEnabled(state: PhoneAppViewState, enabled: boolean): void {
    state.workingFeedbackEnabled = enabled;
    localStorage.setItem("workingFeedbackEnabled", String(enabled));
  }

  @action
  setActivePlayback(
    state: PhoneAppViewState,
    replyId: string | null,
    sessionId: string | null,
  ): void {
    state.activePlaybackReplyId = replyId;
    state.activePlaybackSessionId = sessionId;
    state.speaking = replyId !== null;
  }

  @action
  setVoiceError(state: PhoneAppViewState, error: string): void {
    state.voiceError = error;
  }

  @action
  setInterruptedTail(state: PhoneAppViewState, tail: string): void {
    state.interruptedTail = tail;
  }

  @action
  pauseListening(state: PhoneAppViewState): void {
    if (state.partial.trim()) {
      state.prompt = joinDraftText(state.prompt, state.partial);
    }
    state.partial = "";
    state.listening = false;
    state.offlineRecording = false;
  }

  @action
  clearDraft(state: PhoneAppViewState): void {
    state.startingDictation = false;
    state.listening = false;
    state.offlineRecording = false;
    state.transcribing = false;
    state.prompt = "";
    state.partial = "";
    state.voiceError = "";
  }

  @action
  afterSend(state: PhoneAppViewState): void {
    state.startingDictation = false;
    state.listening = false;
    state.offlineRecording = false;
    state.transcribing = false;
    state.sending = false;
    state.prompt = "";
    state.partial = "";
    state.interruptedTail = "";
    state.voiceError = "";
  }

  @action
  setAutoSpeak(state: PhoneAppViewState, enabled: boolean): void {
    state.autoSpeak = enabled;
    localStorage.setItem("autoSpeak", String(enabled));
  }

  @action
  setVoiceSpeed(state: PhoneAppViewState, speed: number): void {
    const next = clampVoiceSpeed(speed);
    state.voiceSpeed = next;
    localStorage.setItem("voiceSpeed", String(next));
  }

  @action
  setAudioDevices(state: PhoneAppViewState, devices: AudioDevices | null): void {
    state.audioDevices = devices;
  }
}

export const phoneActions = new PhoneActions();
