// Pure, eyes-free hardware volume-key state machine for Vii Phone voice sessions.
//
// Mapping:
// - Idle:
//     Vol Up (1x)   -> Start recording
// - Vii speaking a reply:
//     Vol Up (1x)   -> Barge-in (interrupt reply + start recording)
//     Vol Down (1x) -> Stop/interrupt reply immediately
// - Recording or paused with a draft:
//     Vol Up (1x)   -> Pause recording (if listening) or resume/start recording (if paused)
//     Vol Down (1x) -> Send (after short double-click disambiguation window)
//     Vol Down (2x) -> Discard draft (deliberately harder to trigger accidentally)

export interface VolumeKeySnapshot {
  isPlayingReply: boolean;
  isListening: boolean;
  isBusy: boolean;
  hasDraft: boolean;
  canDiscard?: boolean;
}

export interface VolumeKeyActions {
  onStartRecording: () => void;
  onPauseRecording: () => void;
  onSend: () => void;
  onDiscard: () => void;
  onStopPlayback: () => void;
  onBargeIn: () => void;
  onPassThrough?: (key: "up" | "down") => void;
}

export interface VolumeKeyControllerOptions {
  doubleClickMs?: number;
  getState: () => VolumeKeySnapshot;
  actions: VolumeKeyActions;
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
}

export const DEFAULT_VOLUME_DOUBLE_CLICK_MS = 380;

export class VolumeKeyController {
  private readonly doubleClickMs: number;
  private readonly getState: () => VolumeKeySnapshot;
  private readonly actions: VolumeKeyActions;
  private readonly setTimer: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  private readonly clearTimer: (id: ReturnType<typeof setTimeout>) => void;
  private pendingDownTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(options: VolumeKeyControllerOptions) {
    this.doubleClickMs = options.doubleClickMs ?? DEFAULT_VOLUME_DOUBLE_CLICK_MS;
    this.getState = options.getState;
    this.actions = options.actions;
    this.setTimer = options.setTimer ?? ((fn, ms) => setTimeout(fn, ms));
    this.clearTimer = options.clearTimer ?? ((id) => clearTimeout(id));
  }

  handleKey(key: "up" | "down"): void {
    const snap = this.getState();

    if (key === "up") {
      // Cancel any pending single Vol-Down send if the user hit Vol-Up right after.
      this.cancelPendingDown();
      if (snap.isListening) {
        this.actions.onPauseRecording();
        return;
      }
      if (snap.isBusy) return;
      if (snap.isPlayingReply) {
        this.actions.onBargeIn();
        return;
      }
      this.actions.onStartRecording();
      return;
    }

    // key === "down"
    const canDiscard = snap.canDiscard ?? (snap.isListening || snap.hasDraft);

    if (snap.isListening) {
      this.handleRecordOrDraftDown(snap);
      return;
    }

    if (snap.isPlayingReply) {
      this.cancelPendingDown();
      this.actions.onStopPlayback();
      return;
    }

    if (snap.hasDraft || canDiscard) {
      this.handleRecordOrDraftDown(snap);
      return;
    }

    if (snap.isBusy) {
      // Mid-send or busy transition with nothing discardable: never accidentally change volume.
      return;
    }

    // Idle with no draft and no reply playing -> pass Volume Down through to normal media volume.
    this.actions.onPassThrough?.("down");
  }

  private handleRecordOrDraftDown(snap: VolumeKeySnapshot): void {
    if (this.pendingDownTimer !== null) {
      this.cancelPendingDown();
      this.actions.onDiscard();
      return;
    }
    if (snap.isBusy && !snap.canDiscard) return;
    this.pendingDownTimer = this.setTimer(() => {
      this.pendingDownTimer = null;
      const latest = this.getState();
      if (!latest.isBusy && (latest.isListening || latest.hasDraft)) {
        this.actions.onSend();
      }
    }, this.doubleClickMs);
  }

  cancelPendingDown(): void {
    if (this.pendingDownTimer !== null) {
      this.clearTimer(this.pendingDownTimer);
      this.pendingDownTimer = null;
    }
  }

  dispose(): void {
    this.cancelPendingDown();
  }
}
