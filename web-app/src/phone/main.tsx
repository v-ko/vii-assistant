import type { ChatImagePart, ChatMessage } from "@misli/chat-ui";
import { observer } from "mobx-react-lite";
import {
  type ClipboardEvent,
  StrictMode,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createRoot } from "react-dom/client";
import { CacheFileStoreAdapter } from "sivkit/storage/file-store/CacheFileStoreAdapter";
import {
  CachedFileStoreAdapter,
  DataChannelFileStoreAdapter,
  dataChannelBlobTransport,
} from "sivkit/storage/file-store/DataChannelFileStoreAdapter";
import type { FileStoreAdapter } from "sivkit/storage/file-store/FileStoreAdapter";
import { InMemoryFileStoreAdapter } from "sivkit/storage/file-store/InMemoryFileStoreAdapter";
import "../shared/chatStyles.css";
import {
  AGENT_SYNC_CHANNEL,
  BLOBS_CHANNEL,
  parseChatChannelLabel,
  RPC_CHANNEL,
} from "../shared/call";
import { enrichVoiceReplyMessages } from "../shared/trajectoryProjector";
import { ChatTranscript } from "../shared/ChatTranscript";
import { NewChatSheet } from "../shared/NewChatSheet";
import { PermissionCard } from "../shared/PermissionCard";
import {
  AgentRpcClient,
  type CreateSessionOptions,
  dataChannelRpcTransport,
  RpcError,
} from "../shared/rpcClient";
import { SessionChatLink } from "../shared/SessionChatLink";
import { SessionRoster } from "../shared/SessionRoster";
import type { MediaRef } from "../shared/trajectory";
import { phoneActions } from "./actions";
import { AgentControlLink } from "./agentLink";
import { prepareImageForUpload, readClipboardImage } from "./images";
import { LocalDictationRecorder, type RecordedAudioClip } from "./localRecorder";
import {
  createPendingDictationStorage,
  generateClientId,
  isTransportError,
  PendingDictationQueue,
} from "./pendingDictationStore";
import {
  acquireDictationFocus,
  adjustMediaVolume,
  type AudioDevice,
  audioDevices,
  cancelListening,
  getPendingPushLaunch,
  getPushStatus,
  hasNativePush,
  hasNativeVoice,
  type MusicMode,
  onAppResumed,
  onAudioDevicesChanged,
  onBackButton,
  onNetworkChanged,
  onPushOpened,
  onPushToken,
  onSttPartial,
  onSttResult,
  onSttState,
  onVolumeKey,
  type PushLaunch,
  type PushStatus,
  registerPush,
  releaseDictationFocus,
  setAudioDevice,
  setCanGoBack,
  setInSession,
  setVolumeKeysEnabled,
  startListening,
} from "./native";
import { NativeAndroidAudioPlayer } from "./nativeAudioPlayer";
import { canScanQrCodes, scanQrCode } from "./scan";
import {
  forgetPairing,
  loadPairing,
  type PhoneSessionHandle,
  startPhone,
} from "./session";
import {
  type AgentSessionVS,
  DEFAULT_VOICE_SPEED,
  MAX_VOICE_SPEED,
  MIN_VOICE_SPEED,
  PhoneAppViewState,
  VOICE_SPEED_STEP,
} from "./viewState";
import { VoicePlaybackController, WebAudioPlayer } from "./voicePlayback";
import { VolumeKeyController } from "./volumeKeys";

const appState = new PhoneAppViewState(hasNativeVoice(), Boolean(loadPairing()));

function QrScanner({
  onCode,
  onError,
}: {
  onCode: (text: string) => void;
  onError: (error: unknown) => void;
}) {
  const video = useRef<HTMLVideoElement>(null);
  useEffect(() => scanQrCode(video.current!, onCode, onError), []);
  return <video ref={video} muted playsInline />;
}

const SettingsView = observer(function SettingsView({
  state,
  onPair,
  onForget,
  onPushToken,
}: {
  state: PhoneAppViewState;
  onPair: (text: string) => void;
  onForget: () => void;
  onPushToken?: (token: string) => void;
}) {
  const [pairingText, setPairingText] = useState("");
  const [scanning, setScanning] = useState(false);
  const [scanError, setScanError] = useState("");
  const [pushStatus, setPushStatus] = useState<PushStatus | null>(null);
  const [pushBusy, setPushBusy] = useState(false);
  const [pushError, setPushError] = useState("");
  const [copiedToken, setCopiedToken] = useState(false);
  const pairing = loadPairing();

  useEffect(() => {
    if (!hasNativePush()) return;
    getPushStatus()?.then(setPushStatus, (err) => setPushError(String(err)));
  }, []);

  const handleEnablePush = async () => {
    setPushBusy(true);
    setPushError("");
    try {
      const next = await registerPush();
      if (next) {
        setPushStatus(next);
        if (next.token) {
          phoneActions.appendLog(state, "fcm push token registered");
          onPushToken?.(next.token);
        }
      }
    } catch (err: any) {
      setPushError(String(err?.message || err));
    } finally {
      setPushBusy(false);
    }
  };

  const handleCopyToken = async () => {
    if (!pushStatus?.token || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(pushStatus.token);
      setCopiedToken(true);
      setTimeout(() => setCopiedToken(false), 1500);
    } catch {
      setPushError("Could not copy token to clipboard");
    }
  };

  return (
    <div className="settings-screen">
      <header className="topbar">
        <div className="row" style={{ gap: 8 }}>
          {state.paired && (
            <button className="ghost" onClick={() => phoneActions.setShowSettings(state, false)}>
              ← Back
            </button>
          )}
          <span className="brand">{state.paired ? "Settings" : "Pair with Vii"}</span>
        </div>
        <div className="row" style={{ gap: 6 }}>
          <span className={`dot ${state.dotClass}`} />
          <span className="muted">{state.statusLabel}</span>
        </div>
      </header>

      <section className="card">
        <div className="workspace-title" style={{ marginTop: 0 }}>
          Desktop pairing
        </div>
        {pairing ? (
          <div className="row between" style={{ marginBottom: 10 }}>
            <span className="muted">
              Paired with <strong>{pairing.desktop.name}</strong>
            </span>
            <button className="deny" onClick={onForget}>
              Forget
            </button>
          </div>
        ) : (
          <p className="muted" style={{ marginTop: 0 }}>
            No desktop paired yet. Scan the QR code from vii settings or paste the pairing text.
          </p>
        )}

        {canScanQrCodes && !scanning && (
          <button
            className="primary"
            onClick={() => {
              setScanError("");
              setScanning(true);
            }}
            style={{ marginBottom: 8 }}
          >
            Scan pairing QR code
          </button>
        )}
        {scanning && (
          <div>
            <QrScanner
              onCode={(text) => {
                setScanning(false);
                onPair(text);
              }}
              onError={(err) => {
                setScanning(false);
                setScanError(String(err));
              }}
            />
            <button className="ghost" onClick={() => setScanning(false)} style={{ marginTop: 6 }}>
              Cancel scan
            </button>
          </div>
        )}
        {scanError && <p className="muted">Camera error: {scanError}</p>}

        <textarea
          placeholder="Paste pairing JSON from vii"
          value={pairingText}
          onChange={(e) => setPairingText(e.target.value)}
        />
        <div className="row" style={{ marginTop: 8 }}>
          <button
            className="primary"
            disabled={!pairingText.trim()}
            onClick={() => {
              onPair(pairingText);
              setPairingText("");
            }}
          >
            Pair &amp; connect
          </button>
        </div>
      </section>

      <section className="card">
        <div className="workspace-title" style={{ marginTop: 0 }}>
          Voice &amp; audio
        </div>
        <div className="speed-control" style={{ marginBottom: hasNativeVoice() ? 12 : 0 }}>
          <div className="row between" style={{ marginBottom: 6 }}>
            <span className="muted">Voice speed</span>
            <div className="row" style={{ gap: 6 }}>
              <strong style={{ fontSize: 14, fontVariantNumeric: "tabular-nums" }}>
                {state.voiceSpeed.toFixed(2).replace(/\.00$/, ".0")}×
              </strong>
              {state.voiceSpeed !== DEFAULT_VOICE_SPEED && (
                <button
                  className="chip"
                  onClick={() => phoneActions.setVoiceSpeed(state, DEFAULT_VOICE_SPEED)}
                >
                  Reset
                </button>
              )}
            </div>
          </div>
          <input
            type="range"
            className="speed-slider"
            aria-label="Voice speed"
            min={MIN_VOICE_SPEED}
            max={MAX_VOICE_SPEED}
            step={VOICE_SPEED_STEP}
            value={state.voiceSpeed}
            onChange={(e) => phoneActions.setVoiceSpeed(state, Number(e.target.value))}
          />
          <div className="row between muted" style={{ fontSize: 11, marginTop: 2 }}>
            <span>{MIN_VOICE_SPEED}×</span>
            <span>1.0×</span>
            <span>{MAX_VOICE_SPEED.toFixed(1)}×</span>
          </div>
        </div>
        {hasNativeVoice() && (
          <>
            <div className="row between" style={{ marginBottom: 10 }}>
              <span className="muted">Speech-to-text</span>
              <div className="row">
                <button
                  className={`chip ${state.sttMode === "desktop" ? "chosen" : ""}`}
                  onClick={() => phoneActions.setSttMode(state, "desktop")}
                >
                  Desktop (Parakeet)
                </button>
                <button
                  className={`chip ${state.sttMode === "local" ? "chosen" : ""}`}
                  onClick={() => phoneActions.setSttMode(state, "local")}
                >
                  On-device
                </button>
              </div>
            </div>
            <div className="row between" style={{ marginBottom: 10 }}>
              <span className="muted">Music while dictating</span>
              <div className="row">
                {(
                  [
                    ["pause", "Pause"],
                    ["duck", "Duck"],
                    ["off", "Off"],
                  ] as [MusicMode, string][]
                ).map(([mode, label]) => (
                  <button
                    key={mode}
                    className={`chip ${state.musicMode === mode ? "chosen" : ""}`}
                    onClick={() => phoneActions.setMusicMode(state, mode)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            <div className="row between" style={{ marginBottom: 10 }}>
              <span className="muted">Music on Vii reply</span>
              <div className="row">
                {(
                  [
                    ["pause", "Pause"],
                    ["duck", "Duck"],
                    ["off", "Off"],
                  ] as [MusicMode, string][]
                ).map(([mode, label]) => (
                  <button
                    key={mode}
                    className={`chip ${state.replyMusicMode === mode ? "chosen" : ""}`}
                    onClick={() => phoneActions.setReplyMusicMode(state, mode)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            <div className="row between" style={{ marginBottom: 10 }}>
              <div>
                <div className="muted">Volume keys in call</div>
                <div className="muted" style={{ fontSize: 11, opacity: 0.78 }}>
                  Vol+ record/pause · Vol− send/stop · 2× Vol− discard · Hold for volume
                </div>
              </div>
              <div className="row">
                <button
                  className={`chip ${state.volumeKeysEnabled ? "chosen" : ""}`}
                  onClick={() => phoneActions.setVolumeKeysEnabled(state, true)}
                >
                  On
                </button>
                <button
                  className={`chip ${!state.volumeKeysEnabled ? "chosen" : ""}`}
                  onClick={() => phoneActions.setVolumeKeysEnabled(state, false)}
                >
                  Off
                </button>
              </div>
            </div>
          </>
        )}
        <div className="row between" style={{ marginBottom: 10, marginTop: hasNativeVoice() ? 0 : 10 }}>
          <div>
            <div className="muted">Action earcons</div>
            <div className="muted" style={{ fontSize: 11, opacity: 0.78 }}>
              Quiet headphone tones for start, pause, send &amp; discard
            </div>
          </div>
          <div className="row">
            <button
              className={`chip ${state.earconsEnabled ? "chosen" : ""}`}
              onClick={() => phoneActions.setEarconsEnabled(state, true)}
            >
              On
            </button>
            <button
              className={`chip ${!state.earconsEnabled ? "chosen" : ""}`}
              onClick={() => phoneActions.setEarconsEnabled(state, false)}
            >
              Off
            </button>
          </div>
        </div>
        <div className="row between">
          <div>
            <div className="muted">Working &amp; status tones</div>
            <div className="muted" style={{ fontSize: 11, opacity: 0.78 }}>
              Soft pulse while thinking · disconnect alert
            </div>
          </div>
          <div className="row">
            <button
              className={`chip ${state.workingFeedbackEnabled ? "chosen" : ""}`}
              onClick={() => phoneActions.setWorkingFeedbackEnabled(state, true)}
            >
              On
            </button>
            <button
              className={`chip ${!state.workingFeedbackEnabled ? "chosen" : ""}`}
              onClick={() => phoneActions.setWorkingFeedbackEnabled(state, false)}
            >
              Off
            </button>
          </div>
        </div>
      </section>

      {hasNativePush() && (
        <section className="card">
          <div className="workspace-title" style={{ marginTop: 0 }}>
            Notifications
          </div>
          <div className="row between">
            <span className="muted">
              Push (FCM):{" "}
              <strong>
                {!pushStatus
                  ? "Checking…"
                  : !pushStatus.configured
                    ? "No google-services.json"
                    : pushStatus.token
                      ? "Ready"
                      : pushStatus.permission === "denied"
                        ? "Notifications denied"
                        : "Not registered"}
              </strong>
            </span>
            <div className="row" style={{ gap: 6 }}>
              <button
                className="chip"
                disabled={pushBusy || (pushStatus != null && !pushStatus.configured)}
                onClick={() => void handleEnablePush()}
              >
                {pushBusy ? "Working…" : pushStatus?.token ? "Refresh" : "Enable"}
              </button>
              {pushStatus?.token && (
                <button className="chip" onClick={() => void handleCopyToken()}>
                  {copiedToken ? "Copied" : "Copy token"}
                </button>
              )}
            </div>
          </div>
          {pushError && (
            <p className="muted" style={{ color: "var(--red)", margin: "6px 0 0" }}>
              {pushError}
            </p>
          )}
        </section>
      )}

      <section className="card">
        <div className="workspace-title" style={{ marginTop: 0 }}>
          Connection log
        </div>
        <pre className="log" style={{ maxHeight: 260 }}>
          {state.lines.slice(-60).join("\n") || "No log entries yet."}
        </pre>
      </section>
    </div>
  );
});

const deviceLabel = (device: AudioDevice) =>
  device.kind === "phone"
    ? "Phone"
    : device.kind === "speaker"
      ? "Speaker"
      : device.name || "Bluetooth";

function DeviceIcon({ kind }: { kind: AudioDevice["kind"] }) {
  if (kind === "phone") {
    return (
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6A19.79 19.79 0 0 1 2.12 4.18 2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72c.12.96.36 1.9.7 2.81a2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45c.91.34 1.85.58 2.81.7A2 2 0 0 1 22 16.92z" />
      </svg>
    );
  }
  if (kind === "speaker") {
    return (
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
        <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
        <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
      </svg>
    );
  }
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M3 18v-6a9 9 0 0 1 18 0v6" />
      <path d="M21 19a2 2 0 0 1-2 2h-1a2 2 0 0 1-2-2v-3a2 2 0 0 1 2-2h3z" />
      <path d="M3 19a2 2 0 0 0 2 2h1a2 2 0 0 0 2-2v-3a2 2 0 0 0-2-2H3z" />
    </svg>
  );
}

function VoiceIcon({ on }: { on: boolean }) {
  return on ? (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round">
      <line x1="4" y1="10" x2="4" y2="14" />
      <line x1="9" y1="6" x2="9" y2="18" />
      <line x1="14" y1="3" x2="14" y2="21" />
      <line x1="19" y1="8" x2="19" y2="16" />
    </svg>
  ) : (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
      <line x1="4" y1="10" x2="4" y2="14" opacity="0.45" />
      <line x1="9" y1="6" x2="9" y2="18" opacity="0.45" />
      <line x1="14" y1="3" x2="14" y2="21" opacity="0.45" />
      <line x1="19" y1="8" x2="19" y2="16" opacity="0.45" />
      <line x1="3" y1="3" x2="21" y2="21" strokeWidth="2.4" />
    </svg>
  );
}

function PlusIcon() {
  return (
    <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
      <line x1="12" y1="5" x2="12" y2="19" />
      <line x1="5" y1="12" x2="19" y2="12" />
    </svg>
  );
}

function SendIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
      <line x1="12" y1="19" x2="12" y2="5" />
      <polyline points="5 12 12 5 19 12" />
    </svg>
  );
}

function MicIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
      <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
      <line x1="12" y1="19" x2="12" y2="23" />
      <line x1="8" y1="23" x2="16" y2="23" />
    </svg>
  );
}

function GalleryIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="3" y="3" width="18" height="18" rx="3" />
      <circle cx="8.5" cy="8.5" r="1.5" />
      <polyline points="21 15 16 10 5 21" />
    </svg>
  );
}

function CameraIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
      <circle cx="12" cy="13" r="4" />
    </svg>
  );
}

function PasteIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2" />
      <rect x="8" y="2" width="8" height="4" rx="1" />
    </svg>
  );
}

const CallAudioControls = observer(function CallAudioControls({
  state,
  native,
  onToggleAutoSpeak,
}: {
  state: PhoneAppViewState;
  native: boolean;
  onToggleAutoSpeak: () => void;
}) {
  useEffect(() => {
    if (!native) return;
    const load = () =>
      audioDevices()?.then((found) => phoneActions.setAudioDevices(state, found), () => {});
    audioDevices()?.then((start) => {
      const saved = localStorage.getItem("audioDevice");
      const chosen = start.devices.find((d) => d.kind === saved);
      const headphones = start.devices.some((d) => d.kind === "headphones");
      // Only auto-apply saved communication routing when voice mode is enabled so opening a session
      // doesn't steal A2DP Bluetooth music onto the phone speaker/earpiece.
      if (state.autoSpeak && chosen && !headphones && chosen.id !== start.current) {
        setAudioDevice(chosen.id)?.then(load, () => phoneActions.setAudioDevices(state, start));
      } else {
        phoneActions.setAudioDevices(state, start);
      }
    }, () => {});
    const handle = onAudioDevicesChanged(load);
    return () => void handle?.remove();
  }, [native, state]);

  const found = native ? state.audioDevices : null;
  const devices = found && found.devices.length >= 2 ? found.devices : [];
  return (
    <div className="voice-audio-group">
      {devices.map((device) => {
        const chosen = device.id === found?.current;
        return (
          <button
            key={device.id}
            type="button"
            className={`round-toggle ${chosen ? "chosen" : ""}`}
            aria-label={deviceLabel(device)}
            title={deviceLabel(device)}
            onClick={() => {
              localStorage.setItem("audioDevice", device.kind);
              setAudioDevice(device.id)?.catch(() => {});
            }}
          >
            <DeviceIcon kind={device.kind} />
          </button>
        );
      })}
      <button
        type="button"
        className={`voice-mode-toggle ${state.autoSpeak ? "is-on" : "is-off"}`}
        aria-pressed={state.autoSpeak}
        aria-label={state.autoSpeak ? "Voice mode on" : "Voice mode off"}
        title={state.autoSpeak ? "Voice mode on" : "Voice mode off"}
        onClick={onToggleAutoSpeak}
      >
        <VoiceIcon on={state.autoSpeak} />
        <span>{state.autoSpeak ? "Voice" : "Muted"}</span>
      </button>
    </div>
  );
});

interface PendingAttachment {
  id: string;
  name: string;
  previewUrl: string;
  mediaRef: MediaRef | null;
  uploading: boolean;
  error?: string;
}

const SessionDetail = observer(function SessionDetail({
  state,
  session,
  chatLink,
  rpcClient,
  fileStore,
  sessionHandle,
  playback,
  pendingQueue,
  onSend,
  onCancel,
  onDecide,
}: {
  state: PhoneAppViewState;
  session: AgentSessionVS;
  chatLink: SessionChatLink | null;
  rpcClient: AgentRpcClient | null;
  fileStore: FileStoreAdapter | null;
  sessionHandle: PhoneSessionHandle | null;
  playback: VoicePlaybackController;
  pendingQueue: PendingDictationQueue;
  onSend: (
    text: string,
    attachments?: MediaRef[],
    options?: { voice?: boolean; interruptedTail?: string; clientMessageId?: string },
  ) => Promise<void>;
  onCancel: () => void;
  onDecide: (permissionId: string, decision: "approve" | "deny", note: string) => void;
}) {
  const native = hasNativeVoice();
  const useDesktopStt = state.sttMode === "desktop" || !native;
  const [pendingAttachments, setPendingAttachments] = useState<PendingAttachment[]>([]);
  const [attachError, setAttachError] = useState("");
  const pendingAttachmentsRef = useRef<PendingAttachment[]>([]);
  pendingAttachmentsRef.current = pendingAttachments;
  const galleryInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const composerInputRef = useRef<HTMLTextAreaElement | null>(null);
  const attachSeqRef = useRef(0);
  const imageCacheRef = useRef<Map<string, Promise<string | null>>>(new Map());
  const imageUrlsRef = useRef<string[]>([]);

  // Revoke resolved inline-image object URLs when fileStore changes or SessionDetail unmounts.
  useEffect(() => {
    const cache = imageCacheRef.current;
    const urls = imageUrlsRef.current;
    return () => {
      cache.clear();
      for (const u of urls.splice(0, urls.length)) URL.revokeObjectURL(u);
    };
  }, [fileStore]);

  const resolveImageUrl = useCallback(
    (part: ChatImagePart): Promise<string | null> => {
      if (!fileStore) return Promise.resolve(null);
      const cached = imageCacheRef.current.get(part.src);
      if (cached) return cached;
      const pending = fileStore
        .getFile(part.src)
        .then((blob) => {
          if (part.mime?.startsWith("image/") && blob.type && !blob.type.startsWith("image/")) {
            imageCacheRef.current.delete(part.src);
            return null;
          }
          const url = URL.createObjectURL(blob);
          imageUrlsRef.current.push(url);
          return url;
        })
        .catch(() => {
          imageCacheRef.current.delete(part.src);
          return null;
        });
      imageCacheRef.current.set(part.src, pending);
      return pending;
    },
    [fileStore],
  );

  const composerText = state.composerText;

  // Auto-grow composer textarea smoothly up to its CSS max-height as the user types or dictates,
  // and keep the newest dictated words in view while listening.
  useEffect(() => {
    const el = composerInputRef.current;
    if (!el) return;
    const maxHeight = parseFloat(getComputedStyle(el).maxHeight) || 112;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, maxHeight)}px`;
    if (state.listening) {
      el.scrollTop = el.scrollHeight;
    }
  }, [composerText, state.listening]);
  const dictationIdRef = useRef<string | null>(null);
  // Parallel local MediaRecorder tapping the active mic MediaStream for zero-loss drops.
  const localRecorderRef = useRef<LocalDictationRecorder | null>(null);
  if (localRecorderRef.current === null) {
    localRecorderRef.current = new LocalDictationRecorder({
      onError: (err) => phoneActions.appendLog(state, `local recorder error: ${err}`),
    });
  }
  const localRecorder = localRecorderRef.current;
  // True once the user speaks after a drop (or starts offline), skipping desktop recover cache.
  const recordedPastDropRef = useRef(false);
  // Stable client idempotency key for the active draft's send_prompt retries.
  const pendingClientMsgIdRef = useRef<string | null>(null);
  // Monotonic token invalidating stale async Speak/Pause/Send continuations.
  const speakAttemptRef = useRef(0);
  const rpcClientRef = useRef<AgentRpcClient | null>(rpcClient);
  rpcClientRef.current = rpcClient;
  const sessionHandleRef = useRef<PhoneSessionHandle | null>(sessionHandle);
  sessionHandleRef.current = sessionHandle;
  const prevStatusRef = useRef(session.status);

  const sessionPendingClips = state.pendingDictationsForSession(session.id);

  const voiceActive =
    state.autoSpeak || state.startingDictation || state.listening || state.transcribing;

  // Keep Android foreground service + renderer priority + optional CPU wake lock (only in voice
  // mode) synced while inside this session.
  useEffect(() => {
    if (!native) return;
    setInSession(true, session.title || "Agent session", voiceActive)?.catch(() => {});
  }, [native, session.id, session.title, voiceActive]);

  // Enable hardware volume-key interception only while inside an active voice session.
  useEffect(() => {
    if (!native) return;
    setVolumeKeysEnabled(voiceActive && state.volumeKeysEnabled)?.catch(() => {});
  }, [native, voiceActive, state.volumeKeysEnabled]);

  // Clean up foreground service, active desktop dictation, and hardware mic when leaving the session.
  useEffect(() => {
    return () => {
      speakAttemptRef.current++;
      recordedPastDropRef.current = false;
      pendingClientMsgIdRef.current = null;
      localRecorder.abort();
      const pendingDictation = dictationIdRef.current;
      dictationIdRef.current = null;
      if (pendingDictation) {
        rpcClientRef.current?.cancelDictation(pendingDictation).catch(() => {});
      }
      sessionHandleRef.current?.releaseMicrophone();
      if (native) {
        setVolumeKeysEnabled(false)?.catch(() => {});
        cancelListening()?.catch(() => {});
        releaseDictationFocus()?.catch(() => {});
        setInSession(false)?.catch(() => {});
      }
      for (const att of pendingAttachmentsRef.current) {
        URL.revokeObjectURL(att.previewUrl);
      }
      setPendingAttachments([]);
      setAttachError("");
    };
  }, [native, session.id, localRecorder]);

  // Listen for incremental Parakeet chunk updates and errors pushed over /ws/agent-rpc.
  useEffect(() => {
    if (!rpcClient) return;
    return rpcClient.onEvent((event, params) => {
      const id = typeof params.dictation_id === "string" ? params.dictation_id : "";
      if (!id || id !== dictationIdRef.current) return;
      if (event === "dictation.text") {
        if (!state.offlineRecording) {
          phoneActions.setPartial(state, typeof params.text === "string" ? params.text : "");
        }
      } else if (event === "dictation.error") {
        const code = typeof params.code === "string" ? params.code : "";
        if (code === "audio_disconnected" && state.listening && localRecorder.isRecording) {
          // Keep recording locally when the WebRTC audio channel drops mid-sentence.
          dictationIdRef.current = null;
          recordedPastDropRef.current = true;
          phoneActions.setOfflineRecording(state, true);
          playback.playCue("connection_lost");
          return;
        }
        speakAttemptRef.current++;
        dictationIdRef.current = null;
        recordedPastDropRef.current = false;
        localRecorder.abort();
        sessionHandleRef.current?.releaseMicrophone();
        if (native) releaseDictationFocus()?.catch(() => {});
        phoneActions.setStartingDictation(state, false);
        phoneActions.setTranscribing(state, false);
        phoneActions.setSttState(
          state,
          false,
          typeof params.message === "string" ? params.message : "Transcription failed",
        );
        playback.playCue("error");
      }
    });
  }, [rpcClient, state, native, playback, localRecorder]);

  // If the RPC channel drops mid-dictation, stay recording locally in offline mode instead of
  // aborting the mic and losing audio. Only tear down when no local capture is running.
  useEffect(() => {
    if (!useDesktopStt || state.rpcReady) return;
    if (state.transcribing) {
      // Let finishDictation's rejection flow into handlePauseListening / handleSend so the
      // already-captured local clip is queued with desktopDictationId for fast recovery.
      return;
    }
    if (state.listening && localRecorder.isRecording) {
      dictationIdRef.current = null;
      recordedPastDropRef.current = true;
      if (!state.offlineRecording) {
        phoneActions.setOfflineRecording(state, true);
        if (!state.workingFeedbackEnabled) {
          playback.playCue("connection_lost");
        }
      }
      return;
    }
    if (state.startingDictation || state.listening || dictationIdRef.current) {
      speakAttemptRef.current++;
      dictationIdRef.current = null;
      recordedPastDropRef.current = false;
      localRecorder.abort();
      sessionHandleRef.current?.releaseMicrophone();
      if (native) releaseDictationFocus()?.catch(() => {});
      phoneActions.setStartingDictation(state, false);
      phoneActions.setTranscribing(state, false);
      phoneActions.setSttState(state, false, "Connection lost during dictation");
      playback.playCue("error");
    }
  }, [
    useDesktopStt,
    state.rpcReady,
    state.startingDictation,
    state.listening,
    state.offlineRecording,
    state.transcribing,
    state.workingFeedbackEnabled,
    state,
    native,
    playback,
    localRecorder,
  ]);

  // Native on-device STT event listeners routed into sivkit actions.
  useEffect(() => {
    if (!native) return;
    const hPartial = onSttPartial((text) => {
      if (state.sttMode === "local" && state.listening) phoneActions.setPartial(state, text);
    });
    const hResult = onSttResult((text) => {
      if (state.sttMode === "local" && state.listening) phoneActions.appendSttResult(state, text);
    });
    const hState = onSttState(({ listening, error }) => {
      if (state.sttMode === "local") {
        if (!listening) releaseDictationFocus()?.catch(() => {});
        phoneActions.setSttState(state, listening, error);
      }
    });
    return () => {
      void hPartial?.remove();
      void hResult?.remove();
      void hState?.remove();
    };
  }, [native, state]);

  // Plain assistant text stays silent by default; play a subtle click when a turn finishes
  // in the active chat without an active voice reply playing.
  const status = session.status;
  useEffect(() => {
    const wasRunning = prevStatusRef.current === "running";
    prevStatusRef.current = status;
    if (wasRunning && status !== "running" && !playback.isPlaying && !state.listening) {
      const hasUnplayedVoice = (state.unplayedVoiceCountsBySession.get(session.id) ?? 0) > 0;
      if (!hasUnplayedVoice) {
        playback.playReplyChime("reply");
      }
    }
  }, [status, session.id, playback, state]);

  const draftText = state.draftText;
  const isRunning = status === "running" || status === "inputNeeded";
  const permissions = state.selectedPermissions;
  const canOperate = state.synced && state.rpcReady;

  const sessionVoiceReplies = state.voiceRepliesForSession(session.id);
  const voiceRepliesKey = sessionVoiceReplies
    .map((r) => `${r.id}:${r.status}:${r.duration_ms}`)
    .join("|");

  const transcriptMessages = useMemo<ChatMessage[]>(() => {
    if (chatLink && chatLink.sessionId === session.id && chatLink.messages.length > 0) {
      return enrichVoiceReplyMessages(chatLink.messages, sessionVoiceReplies);
    }
    if (!session.last_message) return [];
    return [
      {
        id: `last:${session.id}`,
        role: "assistant",
        parts: [{ type: "text", text: session.last_message }],
        status: isRunning ? "running" : "complete",
      },
    ];
  }, [chatLink, chatLink?.messages, session.id, session.last_message, isRunning, voiceRepliesKey]);

  const handleSpeak = async () => {
    playback.unlock();
    phoneActions.setVoiceError(state, "");
    if (playback.isPlaying) {
      playback.interrupt({ report: true });
    }
    if (!useDesktopStt) {
      if (native) acquireDictationFocus(state.musicMode)?.catch(() => {});
      playback.playCue("record_start");
      startListening()?.catch((err) => {
        if (native) releaseDictationFocus()?.catch(() => {});
        phoneActions.setVoiceError(state, String(err));
        playback.playCue("error");
      });
      return;
    }
    if (state.startingDictation || state.listening || state.transcribing || state.sending) return;
    const rpc = rpcClientRef.current;
    const handle = sessionHandleRef.current;
    if (!handle) {
      phoneActions.setVoiceError(state, "Microphone session unavailable");
      playback.playCue("error");
      return;
    }
    const online = Boolean(rpc && state.rpcReady);
    if (!online && !localRecorder.isSupported) {
      phoneActions.setVoiceError(state, "Not connected to desktop");
      playback.playCue("error");
      return;
    }
    const attempt = ++speakAttemptRef.current;
    recordedPastDropRef.current = false;
    phoneActions.setStartingDictation(state, true);
    if (native) acquireDictationFocus(state.musicMode)?.catch(() => {});
    playback.playCue("record_start");
    try {
      const stream = await handle.enableMicrophone();
      if (speakAttemptRef.current !== attempt) return;
      // Refresh Android foreground service so newly granted RECORD_AUDIO adds MICROPHONE type.
      if (native) setInSession(true, session.title || "Agent session", true)?.catch(() => {});
      const localStarted = localRecorder.start(stream);

      const liveRpc = rpcClientRef.current;
      if (liveRpc && state.rpcReady) {
        try {
          const { dictation_id } = await liveRpc.startDictation();
          if (speakAttemptRef.current !== attempt) {
            localRecorder.abort();
            liveRpc.cancelDictation(dictation_id).catch(() => {});
            return;
          }
          dictationIdRef.current = dictation_id;
          phoneActions.setOfflineRecording(state, false);
          phoneActions.setSttState(state, true, "");
          return;
        } catch (err: any) {
          if (speakAttemptRef.current !== attempt) return;
          const canFallbackOffline =
            localStarted &&
            localRecorder.isRecording &&
            (isTransportError(err) || (err instanceof RpcError && err.code === "audio_unavailable"));
          if (canFallbackOffline) {
            dictationIdRef.current = null;
            recordedPastDropRef.current = true;
            phoneActions.setOfflineRecording(state, true);
            phoneActions.setSttState(state, true, "");
            playback.playCue("connection_lost");
            return;
          }
          throw err;
        }
      }

      if (localStarted && localRecorder.isRecording) {
        dictationIdRef.current = null;
        recordedPastDropRef.current = true;
        phoneActions.setOfflineRecording(state, true);
        phoneActions.setSttState(state, true, "");
      } else {
        throw new Error("Not connected to desktop");
      }
    } catch (err: any) {
      if (speakAttemptRef.current === attempt) {
        localRecorder.abort();
        handle.releaseMicrophone();
        if (native) releaseDictationFocus()?.catch(() => {});
        phoneActions.setSttState(state, false, String(err?.message || err));
        playback.playCue("error");
      }
    } finally {
      if (speakAttemptRef.current === attempt) {
        phoneActions.setStartingDictation(state, false);
      }
    }
  };

  const enqueueClip = async (
    clip: RecordedAudioClip,
    mode: "send" | "draft",
    opts: {
      sessionId: string;
      prefixText: string;
      voice: boolean;
      interruptedTail: string;
      desktopDictationId?: string;
      recordedPastDrop: boolean;
    },
  ) => {
    await pendingQueue.enqueue({
      sessionId: opts.sessionId,
      mode,
      blob: clip.blob,
      mimeType: clip.mimeType,
      fileName: clip.fileName,
      durationMs: clip.durationMs,
      voice: opts.voice,
      interruptedTail: opts.interruptedTail,
      prefixText: opts.prefixText,
      desktopDictationId: opts.desktopDictationId,
      recordedPastDrop: opts.recordedPastDrop,
    });
  };

  const handlePauseListening = async () => {
    if (!useDesktopStt) {
      playback.playCue("record_pause");
      cancelListening()?.catch(() => {});
      if (native) releaseDictationFocus()?.catch(() => {});
      phoneActions.pauseListening(state);
      return;
    }
    const attempt = ++speakAttemptRef.current;
    const wasOffline = state.offlineRecording;
    const recordedPastDrop = recordedPastDropRef.current || wasOffline;
    const dictId = dictationIdRef.current;
    const rpc = rpcClientRef.current;

    sessionHandleRef.current?.muteMicrophone();
    phoneActions.setStartingDictation(state, false);
    const localClip = await localRecorder.stop();
    if (speakAttemptRef.current !== attempt) return;

    if (wasOffline || !dictId || !rpc || !state.rpcReady) {
      dictationIdRef.current = null;
      recordedPastDropRef.current = false;
      sessionHandleRef.current?.releaseMicrophone();
      if (native) releaseDictationFocus()?.catch(() => {});
      phoneActions.setPartial(state, "");
      phoneActions.setSttState(state, false, "");
      if (localClip) {
        playback.playCue("queued_offline");
        await enqueueClip(localClip, "draft", {
          sessionId: session.id,
          prefixText: "",
          voice: state.autoSpeak,
          interruptedTail: "",
          desktopDictationId: dictId ?? undefined,
          recordedPastDrop: true,
        });
      } else {
        playback.playCue("record_pause");
      }
      return;
    }

    playback.playCue("record_pause");
    phoneActions.setTranscribing(state, true);
    try {
      const { text } = await rpc.finishDictation(dictId);
      if (speakAttemptRef.current !== attempt || dictationIdRef.current !== dictId) return;
      dictationIdRef.current = null;
      recordedPastDropRef.current = false;
      phoneActions.appendSttResult(state, text);
      phoneActions.setSttState(state, false);
    } catch (err: any) {
      if (speakAttemptRef.current !== attempt || dictationIdRef.current !== dictId) return;
      dictationIdRef.current = null;
      recordedPastDropRef.current = false;
      if (isTransportError(err) && localClip) {
        phoneActions.setPartial(state, "");
        phoneActions.setSttState(state, false, "");
        playback.playCue("queued_offline");
        await enqueueClip(localClip, "draft", {
          sessionId: session.id,
          prefixText: "",
          voice: state.autoSpeak,
          interruptedTail: "",
          desktopDictationId: dictId,
          recordedPastDrop,
        });
      } else {
        phoneActions.setSttState(state, false, String(err?.message || err));
        playback.playCue("error");
      }
    } finally {
      if (speakAttemptRef.current === attempt) {
        sessionHandleRef.current?.releaseMicrophone();
        if (native) releaseDictationFocus()?.catch(() => {});
        phoneActions.setTranscribing(state, false);
      }
    }
  };

  const handleCancelDraft = () => {
    const hadAnything = Boolean(
      state.startingDictation ||
        state.listening ||
        state.transcribing ||
        state.draftText ||
        pendingAttachmentsRef.current.length > 0,
    );
    speakAttemptRef.current++;
    recordedPastDropRef.current = false;
    pendingClientMsgIdRef.current = null;
    if (useDesktopStt) {
      localRecorder.abort();
      sessionHandleRef.current?.releaseMicrophone();
      const dictId = dictationIdRef.current;
      dictationIdRef.current = null;
      if (dictId) {
        rpcClientRef.current?.cancelDictation(dictId).catch(() => {});
      }
    } else {
      cancelListening()?.catch(() => {});
    }
    if (native) releaseDictationFocus()?.catch(() => {});
    for (const att of pendingAttachmentsRef.current) {
      URL.revokeObjectURL(att.previewUrl);
    }
    setPendingAttachments([]);
    setAttachError("");
    phoneActions.clearDraft(state);
    if (hadAnything) {
      playback.playCue("discard");
    } else if (sessionPendingClips.length > 0) {
      void pendingQueue.discardLatestForSession(session.id);
      playback.playCue("discard");
    }
  };

  const attachBlobs = async (blobs: Blob[], fallbackName: string) => {
    if (!fileStore) {
      setAttachError("Blob channel not connected yet");
      return;
    }
    setAttachError("");
    for (const raw of blobs) {
      if (raw.type && !raw.type.startsWith("image/")) continue;
      const id = `att-${++attachSeqRef.current}`;
      const prepared = await prepareImageForUpload(raw, fallbackName);
      const previewUrl = URL.createObjectURL(prepared.blob);
      setPendingAttachments((prev) => [
        ...prev,
        { id, name: prepared.name, previewUrl, mediaRef: null, uploading: true },
      ]);
      try {
        const res = await fileStore.addFile(prepared.blob, prepared.name);
        const mediaRef: MediaRef = {
          hash: res.hash || null,
          path: res.path,
          mime: prepared.mime,
          width: prepared.width,
          height: prepared.height,
          byte_size: prepared.blob.size,
        };
        setPendingAttachments((prev) =>
          prev.map((item) =>
            item.id === id ? { ...item, mediaRef, uploading: false } : item,
          ),
        );
      } catch (err: any) {
        setPendingAttachments((prev) =>
          prev.map((item) =>
            item.id === id
              ? { ...item, uploading: false, error: String(err?.message || err) }
              : item,
          ),
        );
      }
    }
  };

  const removePendingAttachment = (id: string) => {
    setPendingAttachments((prev) => {
      const target = prev.find((a) => a.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((a) => a.id !== id);
    });
  };

  const handlePasteImages = (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const items = Array.from(e.clipboardData?.items ?? []);
    const images: Blob[] = [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) images.push(file);
      }
    }
    if (images.length > 0) {
      e.preventDefault();
      void attachBlobs(images, "clipboard.png");
    }
  };

  const handlePasteButton = async () => {
    setAttachError("");
    try {
      const blob = await readClipboardImage();
      if (!blob) {
        setAttachError("No image found in clipboard");
        return;
      }
      await attachBlobs([blob], "clipboard.png");
    } catch (err: any) {
      setAttachError(String(err?.message || "Clipboard image access unavailable"));
    }
  };

  const readyAttachments = pendingAttachments
    .filter((a): a is PendingAttachment & { mediaRef: MediaRef } => a.mediaRef !== null)
    .map((a) => a.mediaRef);
  const uploadingAttachments = pendingAttachments.some((a) => a.uploading);

  const handleSend = async () => {
    if (!session.can_prompt || state.transcribing || state.sending || uploadingAttachments) return;
    const targetSessionId = session.id;
    let textToSend = draftText;

    if (useDesktopStt && state.listening) {
      const attempt = ++speakAttemptRef.current;
      const wasOffline = state.offlineRecording;
      const recordedPastDrop = recordedPastDropRef.current || wasOffline;
      const dictId = dictationIdRef.current;
      const rpc = rpcClientRef.current;
      const prefixText = state.prompt.trim();
      const interruptedTail = state.interruptedTail;
      const voice = state.autoSpeak;

      sessionHandleRef.current?.muteMicrophone();
      phoneActions.setStartingDictation(state, false);
      const localClip = await localRecorder.stop();
      if (speakAttemptRef.current !== attempt) return;

      if (wasOffline || !dictId || !rpc || !state.rpcReady) {
        dictationIdRef.current = null;
        recordedPastDropRef.current = false;
        sessionHandleRef.current?.releaseMicrophone();
        if (native) releaseDictationFocus()?.catch(() => {});
        if (localClip) {
          phoneActions.afterSend(state);
          playback.playCue("queued_offline");
          await enqueueClip(localClip, "send", {
            sessionId: targetSessionId,
            prefixText,
            voice,
            interruptedTail,
            desktopDictationId: dictId ?? undefined,
            recordedPastDrop: true,
          });
        } else {
          phoneActions.setSttState(state, false, "");
          playback.playCue("interrupt");
        }
        return;
      }

      phoneActions.setTranscribing(state, true);
      try {
        const { text } = await rpc.finishDictation(dictId);
        if (speakAttemptRef.current !== attempt || dictationIdRef.current !== dictId) return;
        dictationIdRef.current = null;
        recordedPastDropRef.current = false;
        // Commit transcribed text into the draft first so a failed send never loses it.
        phoneActions.appendSttResult(state, text);
        phoneActions.setSttState(state, false);
        textToSend = state.prompt.trim();
      } catch (err: any) {
        if (speakAttemptRef.current !== attempt || dictationIdRef.current !== dictId) return;
        dictationIdRef.current = null;
        recordedPastDropRef.current = false;
        if (isTransportError(err) && localClip) {
          phoneActions.afterSend(state);
          playback.playCue("queued_offline");
          await enqueueClip(localClip, "send", {
            sessionId: targetSessionId,
            prefixText,
            voice,
            interruptedTail,
            desktopDictationId: dictId,
            recordedPastDrop,
          });
          return;
        }
        phoneActions.setSttState(state, false, String(err?.message || err));
        playback.playCue("error");
        return;
      } finally {
        if (speakAttemptRef.current === attempt) {
          sessionHandleRef.current?.releaseMicrophone();
          if (native) releaseDictationFocus()?.catch(() => {});
          phoneActions.setTranscribing(state, false);
        }
      }
      if (!textToSend && readyAttachments.length === 0) {
        playback.playCue("interrupt");
        return;
      }
    } else {
      if (!useDesktopStt && state.listening) {
        cancelListening()?.catch(() => {});
        if (native) releaseDictationFocus()?.catch(() => {});
        phoneActions.pauseListening(state);
        textToSend = state.prompt.trim();
      }
      if (!textToSend && readyAttachments.length === 0) {
        playback.playCue("interrupt");
        return;
      }
    }

    const toSendAttachments = readyAttachments.length > 0 ? readyAttachments : undefined;
    const interruptedTail = state.interruptedTail || undefined;
    const clientMessageId = pendingClientMsgIdRef.current ?? generateClientId();
    pendingClientMsgIdRef.current = clientMessageId;

    // If connection dropped right before send_prompt for a text/voice prompt, queue for auto-send.
    if ((!canOperate || !rpcClientRef.current) && !toSendAttachments && textToSend) {
      pendingClientMsgIdRef.current = null;
      phoneActions.afterSend(state);
      playback.playCue("queued_offline");
      await pendingQueue.enqueue({
        id: clientMessageId,
        sessionId: targetSessionId,
        mode: "send",
        blob: null,
        mimeType: "",
        fileName: "",
        durationMs: 0,
        voice: state.autoSpeak,
        interruptedTail: interruptedTail ?? "",
        prefixText: "",
        transcribedText: textToSend,
      });
      return;
    }

    phoneActions.setSending(state, true);
    playback.playCue("send");
    try {
      await onSend(textToSend, toSendAttachments, {
        voice: state.autoSpeak,
        interruptedTail,
        clientMessageId,
      });
      pendingClientMsgIdRef.current = null;
      if (state.selectedSessionId === targetSessionId) {
        for (const att of pendingAttachmentsRef.current) {
          URL.revokeObjectURL(att.previewUrl);
        }
        setPendingAttachments([]);
        setAttachError("");
        phoneActions.afterSend(state);
      }
    } catch (err: any) {
      if (isTransportError(err) && !toSendAttachments && textToSend) {
        pendingClientMsgIdRef.current = null;
        phoneActions.setRpcError(state, "");
        if (state.selectedSessionId === targetSessionId) {
          phoneActions.afterSend(state);
        }
        playback.playCue("queued_offline");
        await pendingQueue.enqueue({
          id: clientMessageId,
          sessionId: targetSessionId,
          mode: "send",
          blob: null,
          mimeType: "",
          fileName: "",
          durationMs: 0,
          voice: state.autoSpeak,
          interruptedTail: interruptedTail ?? "",
          prefixText: "",
          transcribedText: textToSend,
        });
      } else {
        // Error is surfaced via state.rpcError; keep draft intact so the user can retry.
        playback.playCue("error");
      }
    } finally {
      phoneActions.setSending(state, false);
    }
  };

  const handleStop = () => {
    const didInterrupt = playback.isPlaying || (isRunning && canOperate && session.can_cancel);
    if (playback.isPlaying) {
      playback.interrupt({ report: true });
    }
    if (isRunning && canOperate && session.can_cancel) onCancel();
    if (didInterrupt) {
      playback.playCue("interrupt");
    }
  };

  // Fresh action/state refs for eyes-free hardware volume-key dispatch.
  const canStartLocalOffline = Boolean(useDesktopStt && localRecorder.isSupported);
  const volumeHandlersRef = useRef({
    canOperate,
    canStartLocalOffline,
    canPrompt: session.can_prompt,
    isListening: state.listening,
    isBusy: state.startingDictation || state.transcribing || state.sending,
    hasDraft: Boolean(draftText || readyAttachments.length > 0),
    canDiscard: Boolean(
      state.startingDictation ||
        state.listening ||
        state.transcribing ||
        draftText ||
        readyAttachments.length > 0 ||
        sessionPendingClips.length > 0,
    ),
    handleSpeak,
    handlePauseListening,
    handleSend,
    handleCancelDraft,
  });
  volumeHandlersRef.current = {
    canOperate,
    canStartLocalOffline,
    canPrompt: session.can_prompt,
    isListening: state.listening,
    isBusy: state.startingDictation || state.transcribing || state.sending,
    hasDraft: Boolean(draftText || readyAttachments.length > 0),
    canDiscard: Boolean(
      state.startingDictation ||
        state.listening ||
        state.transcribing ||
        draftText ||
        readyAttachments.length > 0 ||
        sessionPendingClips.length > 0,
    ),
    handleSpeak,
    handlePauseListening,
    handleSend,
    handleCancelDraft,
  };

  useEffect(() => {
    if (!native || !voiceActive || !state.volumeKeysEnabled) return;
    const controller = new VolumeKeyController({
      getState: () => {
        const cur = volumeHandlersRef.current;
        return {
          isPlayingReply: playback.isPlaying,
          isListening: cur.isListening,
          isBusy: cur.isBusy,
          hasDraft: cur.hasDraft,
          canDiscard: cur.canDiscard,
        };
      },
      actions: {
        onStartRecording: () => {
          const cur = volumeHandlersRef.current;
          if (!cur.canPrompt || (!cur.canOperate && !cur.canStartLocalOffline)) {
            playback.playCue("error");
            return;
          }
          void cur.handleSpeak();
        },
        onPauseRecording: () => {
          void volumeHandlersRef.current.handlePauseListening();
        },
        onSend: () => {
          const cur = volumeHandlersRef.current;
          if (!cur.canPrompt || (!cur.canOperate && !cur.isListening && !cur.hasDraft)) {
            playback.playCue("error");
            return;
          }
          void cur.handleSend();
        },
        onDiscard: () => {
          volumeHandlersRef.current.handleCancelDraft();
        },
        onStopPlayback: () => {
          playback.interrupt({ report: true });
          playback.playCue("interrupt");
        },
        onBargeIn: () => {
          const cur = volumeHandlersRef.current;
          if (!cur.canPrompt || (!cur.canOperate && !cur.canStartLocalOffline)) {
            playback.interrupt({ report: true });
            playback.playCue("interrupt");
            return;
          }
          void cur.handleSpeak();
        },
        onPassThrough: (key) => {
          adjustMediaVolume(key === "up" ? 1 : -1)?.catch(() => {});
        },
      },
    });
    const handle = onVolumeKey((ev) => controller.handleKey(ev.key));
    return () => {
      controller.dispose();
      void handle?.remove();
    };
  }, [native, voiceActive, state.volumeKeysEnabled, playback]);

  // Subtle periodic "still working" audio pulse while the agent is busy in an active voice session.
  const agentBusy = isRunning || state.sending || state.transcribing;
  useEffect(() => {
    if (
      !voiceActive ||
      !state.workingFeedbackEnabled ||
      !canOperate ||
      !agentBusy ||
      state.listening ||
      state.speaking
    ) {
      return;
    }
    let intervalId: ReturnType<typeof setInterval> | null = null;
    const startTimer = setTimeout(() => {
      playback.playCue("working_pulse", false, true);
      intervalId = setInterval(() => {
        playback.playCue("working_pulse", false, true);
      }, 5000);
    }, 3500);
    return () => {
      clearTimeout(startTimer);
      if (intervalId !== null) clearInterval(intervalId);
    };
  }, [
    voiceActive,
    state.workingFeedbackEnabled,
    canOperate,
    agentBusy,
    state.listening,
    state.speaking,
    playback,
  ]);

  // Distinct audio + haptic alert when the desktop connection drops or recovers during a voice call.
  const wasConnectedRef = useRef(canOperate);
  const alertedDisconnectRef = useRef(false);
  useEffect(() => {
    const prevConnected = wasConnectedRef.current;
    wasConnectedRef.current = canOperate;
    if (!voiceActive || !state.workingFeedbackEnabled) {
      alertedDisconnectRef.current = false;
      return;
    }
    let reminderTimer: ReturnType<typeof setTimeout> | null = null;
    if (prevConnected && !canOperate) {
      alertedDisconnectRef.current = true;
      playback.playCue("connection_lost", true, true);
      reminderTimer = setTimeout(() => {
        if (!wasConnectedRef.current && alertedDisconnectRef.current) {
          playback.playCue("connection_lost", true, true);
        }
      }, 10_000);
    } else if (!prevConnected && canOperate && alertedDisconnectRef.current) {
      alertedDisconnectRef.current = false;
      playback.playCue("connection_restored", true, true);
    }
    return () => {
      if (reminderTimer !== null) clearTimeout(reminderTimer);
    };
  }, [canOperate, voiceActive, state.workingFeedbackEnabled, playback]);

  const hasClearableDraft = Boolean(
    state.startingDictation ||
      state.listening ||
      state.transcribing ||
      draftText ||
      pendingAttachments.length > 0,
  );
  const canSendNow = Boolean(
    session.can_prompt &&
      !state.startingDictation &&
      !state.transcribing &&
      !state.sending &&
      !uploadingAttachments &&
      ((canOperate &&
        (draftText || readyAttachments.length > 0 || (useDesktopStt && state.listening))) ||
        (!canOperate &&
          ((useDesktopStt && state.listening) || (draftText && readyAttachments.length === 0)))),
  );
  const canAttach = Boolean(canOperate && session.can_prompt && fileStore);
  const canStartSpeak = Boolean(
    session.can_prompt &&
      !state.startingDictation &&
      !state.transcribing &&
      !state.sending &&
      (canOperate || canStartLocalOffline),
  );

  return (
    <div className="session-screen">
      {/* Compact session header */}
      <div className="session-header">
        <button className="ghost" onClick={() => phoneActions.selectSession(state, null)}>
          ← Back
        </button>
        <div className="session-title" style={{ flex: 1, textAlign: "center" }}>
          {session.title || "New session"}
        </div>
        {state.speaking && <span className="pill running">Speaking…</span>}
        <span className={`pill ${status}`}>{status}</span>
      </div>

      {/* Transcript area with inline images */}
      <div className="session-feed">
        {permissions.map((perm) => (
          <PermissionCard
            key={perm.id}
            permission={perm}
            sessionTitle={session.title || "Session"}
            decided={state.decidedPermissionIds.has(perm.id)}
            disabled={!canOperate || !session.can_approve}
            onDecide={onDecide}
          />
        ))}

        {state.rpcError && (
          <div className="muted" style={{ color: "var(--red)" }}>
            {state.rpcError}
          </div>
        )}

        <ChatTranscript
          messages={transcriptMessages}
          isRunning={isRunning}
          compact={true}
          showComposer={false}
          resolveImageUrl={fileStore ? resolveImageUrl : undefined}
          onImageClick={(src, part) =>
            phoneActions.openLightbox(state, { src, alt: part.alt || "Attachment" })
          }
          activeVoiceReplyId={state.activePlaybackReplyId}
          onPlayVoiceReply={(part) => {
            playback.unlock();
            if (!part.replyId) return;
            const reply = state.voiceRepliesById.get(part.replyId);
            if (!reply) {
              phoneActions.setVoiceError(state, "Voice clip is no longer cached on desktop.");
              return;
            }
            phoneActions.setVoiceError(state, "");
            void playback.playReply(reply);
          }}
          onStopVoiceReply={() => {
            playback.interrupt({ report: true });
          }}
          emptyText={
            session.has_history && (!chatLink || !chatLink.synced)
              ? "Loading history…"
              : "No reply yet."
          }
        />
      </div>

      {/* Unified bottom dock: status + staged attachments + attach tray + composer pill + voice bar */}
      <div className="session-dock">
        <input
          ref={galleryInputRef}
          type="file"
          accept="image/*"
          multiple
          style={{ display: "none" }}
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            e.target.value = "";
            if (files.length > 0) void attachBlobs(files, "photo.jpg");
          }}
        />
        <input
          ref={cameraInputRef}
          type="file"
          accept="image/*"
          capture="environment"
          style={{ display: "none" }}
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            e.target.value = "";
            if (files.length > 0) void attachBlobs(files, "camera.jpg");
          }}
        />

        {(state.startingDictation ||
          state.listening ||
          state.transcribing ||
          state.sending ||
          uploadingAttachments ||
          Boolean(state.interruptedTail) ||
          state.voiceError ||
          attachError) && (
          <div className="row between" style={{ padding: "0 4px" }}>
            {state.sending ? (
              <span className="muted">Sending…</span>
            ) : state.transcribing ? (
              <span className="muted">Transcribing…</span>
            ) : uploadingAttachments ? (
              <span className="muted">Uploading image…</span>
            ) : state.startingDictation ? (
              <span className="muted">Starting mic…</span>
            ) : (
              state.listening && (
                <span className="muted">
                  <span className={`recording-dot ${state.offlineRecording ? "offline" : ""}`} />
                  {state.offlineRecording
                    ? "Recording offline — will sync on reconnect"
                    : useDesktopStt
                      ? "Listening (Parakeet)…"
                      : "Listening…"}
                </span>
              )
            )}
            {state.interruptedTail && (
              <span className="muted">
                Stopped after: “{state.interruptedTail.slice(0, 48)}”
              </span>
            )}
            {(state.voiceError || attachError) && (
              <span className="muted" style={{ color: "var(--red)" }}>
                {state.voiceError || attachError}
              </span>
            )}
          </div>
        )}

        {pendingAttachments.length > 0 && (
          <div className="attach-strip">
            {pendingAttachments.map((att) => (
              <div key={att.id} className="attach-thumb">
                <button
                  type="button"
                  className="attach-preview-btn"
                  onClick={() =>
                    phoneActions.openLightbox(state, { src: att.previewUrl, alt: att.name })
                  }
                >
                  <img src={att.previewUrl} alt={att.name} />
                </button>
                {att.uploading && <span className="attach-badge">…</span>}
                {att.error && (
                  <span className="attach-badge error" title={att.error}>
                    !
                  </span>
                )}
                <button
                  type="button"
                  className="attach-remove"
                  aria-label="Remove attachment"
                  onClick={() => removePendingAttachment(att.id)}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        )}

        {state.showAttachTray && (
          <div className="attach-tray">
            <button
              type="button"
              className="attach-option"
              disabled={!canAttach}
              onClick={() => {
                phoneActions.setShowAttachTray(state, false);
                galleryInputRef.current?.click();
              }}
            >
              <GalleryIcon />
              <span>Gallery</span>
            </button>
            <button
              type="button"
              className="attach-option"
              disabled={!canAttach}
              onClick={() => {
                phoneActions.setShowAttachTray(state, false);
                cameraInputRef.current?.click();
              }}
            >
              <CameraIcon />
              <span>Camera</span>
            </button>
            <button
              type="button"
              className="attach-option"
              disabled={!canAttach}
              onClick={() => {
                phoneActions.setShowAttachTray(state, false);
                void handlePasteButton();
              }}
            >
              <PasteIcon />
              <span>Paste</span>
            </button>
          </div>
        )}

        {sessionPendingClips.length > 0 && (
          <div className="pending-voice-list">
            {sessionPendingClips.map((clip) => {
              const sec = clip.durationMs > 0 ? Math.max(1, Math.round(clip.durationMs / 1000)) : 0;
              const kindLabel = clip.mode === "draft" ? "draft" : "send";
              const statusText = clip.syncing
                ? `Syncing voice ${kindLabel}${sec ? ` (${sec}s)` : ""}…`
                : clip.lastError
                  ? `Sync failed: ${clip.lastError}`
                  : canOperate
                    ? `Queued voice ${kindLabel}${sec ? ` (${sec}s)` : ""} — syncing…`
                    : `Pending voice clip${sec ? ` (${sec}s)` : ""} — waiting for connection`;
              return (
                <div
                  key={clip.id}
                  className={`pending-voice-pill ${clip.lastError ? "error" : ""}`}
                >
                  <div className="pending-voice-meta">
                    <span className={`dot ${clip.lastError ? "error" : "connecting"}`} />
                    <span className="pending-voice-text" title={statusText}>
                      {statusText}
                    </span>
                  </div>
                  <div className="pending-voice-actions">
                    <button
                      type="button"
                      className="chip"
                      disabled={clip.syncing || !canOperate}
                      onClick={() => void pendingQueue.retry(clip.id)}
                    >
                      Retry
                    </button>
                    <button
                      type="button"
                      className="chip"
                      onClick={() => {
                        void pendingQueue.discard(clip.id);
                        playback.playCue("discard");
                      }}
                    >
                      Discard
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {/* Unified pill composer */}
        <div className={`composer-pill ${state.listening ? "listening" : ""}`}>
          <button
            type="button"
            className={`composer-circle attach-toggle ${state.showAttachTray ? "open" : ""}`}
            aria-label="Attach image"
            disabled={!canAttach}
            onClick={() => phoneActions.setShowAttachTray(state, !state.showAttachTray)}
          >
            <PlusIcon />
          </button>

          <textarea
            ref={composerInputRef}
            className="composer-input"
            rows={1}
            placeholder={
              !session.can_prompt
                ? "Session is read-only"
                : state.transcribing
                  ? "Transcribing…"
                  : state.listening
                    ? useDesktopStt
                      ? "Listening… tap ↑ to send"
                      : "Listening…"
                    : "Message…"
            }
            readOnly={state.listening}
            disabled={!session.can_prompt || state.transcribing || state.sending}
            value={composerText}
            onPaste={handlePasteImages}
            onFocus={() => {
              if (state.showAttachTray) phoneActions.setShowAttachTray(state, false);
            }}
            onChange={(e) => {
              if (state.listening) return;
              pendingClientMsgIdRef.current = null;
              phoneActions.setPrompt(state, e.target.value);
            }}
          />

          {hasClearableDraft && (
            <button
              type="button"
              className="composer-circle clear-btn"
              aria-label="Clear draft"
              onClick={handleCancelDraft}
            >
              ×
            </button>
          )}

          <button
            type="button"
            className="composer-circle send-btn"
            aria-label="Send"
            disabled={!canSendNow}
            onClick={() => void handleSend()}
          >
            <SendIcon />
          </button>
        </div>

        {/* Single compact voice + audio routing row */}
        <div className="voice-bar">
          <CallAudioControls
            state={state}
            native={native}
            onToggleAutoSpeak={() => {
              playback.unlock();
              const next = !state.autoSpeak;
              phoneActions.setAutoSpeak(state, next);
              if (!next && playback.isPlaying) {
                playback.interrupt({ report: false });
              }
            }}
          />

          <div className="voice-actions">
            {state.listening ? (
              <button
                type="button"
                className="voice-pill warn"
                disabled={state.transcribing || state.sending}
                onClick={() => void handlePauseListening()}
              >
                {state.transcribing ? "Transcribing…" : "Pause"}
              </button>
            ) : (
              <button
                type="button"
                className="voice-pill approve"
                disabled={!canStartSpeak}
                onClick={() => void handleSpeak()}
              >
                <MicIcon />
                <span>
                  {state.startingDictation
                    ? "Starting…"
                    : !canOperate && canStartLocalOffline
                      ? "Speak offline"
                      : "Speak"}
                </span>
              </button>
            )}
            {(isRunning || state.speaking) && (
              <button
                type="button"
                className="voice-pill stop"
                disabled={(!canOperate || !session.can_cancel) && !state.speaking}
                onClick={handleStop}
              >
                Stop
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
});

const App = observer(function App({ state }: { state: PhoneAppViewState }) {
  const [pairingOffer, setPairingOffer] = useState("");
  const [connectSeq, setConnectSeq] = useState(() => (loadPairing() ? 1 : 0));
  const [activeChatLink, setActiveChatLink] = useState<SessionChatLink | null>(null);
  const [rpcClient, setRpcClient] = useState<AgentRpcClient | null>(null);
  const [fileStore, setFileStore] = useState<FileStoreAdapter | null>(null);
  const [sessionHandle, setSessionHandle] = useState<PhoneSessionHandle | null>(null);
  const [creatingChat, setCreatingChat] = useState(false);
  const [createError, setCreateError] = useState("");
  const [pendingPushTarget, setPendingPushTarget] = useState<{
    sessionId: string;
    replyId?: string;
  } | null>(null);
  const [pendingPlayReply, setPendingPlayReply] = useState<{
    sessionId: string;
    replyId: string;
  } | null>(null);
  const [documentVisible, setDocumentVisible] = useState<boolean>(
    typeof document === "undefined" ? true : !document.hidden,
  );
  const [pushToken, setPushToken] = useState<string | null>(null);
  const lastSyncedPushRef = useRef<{ client: AgentRpcClient; token: string } | null>(null);
  const controlRef = useRef<AgentControlLink | null>(null);
  const rpcRef = useRef<AgentRpcClient | null>(null);
  const fileStoreRef = useRef<FileStoreAdapter | null>(null);
  fileStoreRef.current = fileStore;
  const blobRemoteRef = useRef<DataChannelFileStoreAdapter | null>(null);
  const localCacheRef = useRef<FileStoreAdapter | null>(null);
  const sessionHandleRef = useRef<PhoneSessionHandle | null>(null);
  const chatLinkRef = useRef<SessionChatLink | null>(null);

  // App-level playback controller survives session switches and guarantees no leaked audio.
  const playbackRef = useRef<VoicePlaybackController | null>(null);
  if (playbackRef.current === null) {
    playbackRef.current = new VoicePlaybackController({
      fetchBlob: async (path) => {
        const fs = fileStoreRef.current;
        if (!fs) throw new Error("Blob channel not connected yet");
        const blob = await fs.getFile(path);
        return blob.arrayBuffer();
      },
      player: hasNativeVoice()
        ? new NativeAndroidAudioPlayer(
            () => state.replyMusicMode,
            () => state.earconsEnabled,
          )
        : new WebAudioPlayer(() => state.earconsEnabled),
      onStateChange: (replyId, sessionId) => {
        phoneActions.setActivePlayback(state, replyId, sessionId);
      },
      onMarkPlayed: (replyId, heardCharOffset) => {
        rpcRef.current?.markVoiceReplyPlayed(replyId, heardCharOffset).catch(() => {});
      },
      onInterrupted: (report) => {
        if (report.heardTail) {
          phoneActions.setInterruptedTail(state, report.heardTail);
        }
        rpcRef.current
          ?.reportVoiceInterrupted(
            report.sessionId,
            report.replyId,
            report.positionMs,
            report.heardTail,
            report.heardCharOffset,
          )
          .catch(() => {});
      },
      onError: (msg) => {
        phoneActions.setVoiceError(state, msg);
        playbackRef.current?.playCue("error");
      },
      onDiagnostic: (line) => {
        phoneActions.appendLog(state, line);
      },
    });
  }
  const playback = playbackRef.current;

  // App-level persistent IndexedDB outbox for offline voice clips (survives reloads & session switches).
  const pendingQueueRef = useRef<PendingDictationQueue | null>(null);
  if (pendingQueueRef.current === null) {
    pendingQueueRef.current = new PendingDictationQueue(createPendingDictationStorage(), {
      getDeps: () => ({
        ready: state.synced && state.rpcReady,
        rpc: rpcRef.current,
        fileStore: fileStoreRef.current,
      }),
      onCommitDraft: (sessionId, text) => {
        phoneActions.appendDraftForSession(state, sessionId, text);
      },
      onSent: () => {
        playbackRef.current?.playCue("send");
      },
      onQueueChanged: (items) => {
        phoneActions.setPendingDictations(state, items);
      },
      onLog: (line) => {
        phoneActions.appendLog(state, line);
      },
    });
  }
  const pendingQueue = pendingQueueRef.current;

  useEffect(() => {
    void pendingQueue.init().then(() => {
      if (state.synced && state.rpcReady) {
        void pendingQueue.drain();
      }
    });
    return () => {
      pendingQueue.dispose();
    };
  }, [pendingQueue, state]);

  useEffect(() => {
    if (!state.synced || !state.rpcReady) return;
    void pendingQueue.retry();
  }, [pendingQueue, state.synced, state.rpcReady, fileStore]);

  useEffect(() => {
    playback.setPlaybackRate(state.voiceSpeed);
  }, [playback, state.voiceSpeed]);

  useEffect(() => {
    const unlock = () => playback.unlock();
    window.addEventListener("pointerdown", unlock, { passive: true });
    window.addEventListener("keydown", unlock, { passive: true });
    return () => {
      window.removeEventListener("pointerdown", unlock);
      window.removeEventListener("keydown", unlock);
      playback.dispose();
    };
  }, [playback]);

  // Initialize local Cache API store once for read-through blob caching.
  useEffect(() => {
    let active = true;
    const initLocal = async () => {
      if (typeof caches !== "undefined") {
        try {
          const cacheStore = new CacheFileStoreAdapter("phone", "vii-blobs-v2");
          await cacheStore.init();
          if (active) localCacheRef.current = cacheStore;
          return;
        } catch {
          // Fall back to in-memory cache when Cache API is unavailable.
        }
      }
      if (active) localCacheRef.current = new InMemoryFileStoreAdapter();
    };
    void initLocal();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!hasNativePush()) return;
    const handleLaunch = (launch: PushLaunch) => {
      phoneActions.appendLog(
        state,
        `push opened: type=${launch.type} action=${launch.action}${launch.sessionId ? ` session=${launch.sessionId}` : ""}${launch.replyId ? ` reply=${launch.replyId}` : ""}`,
      );
      phoneActions.setShowSettings(state, false);
      if (launch.sessionId) {
        setPendingPushTarget({
          sessionId: launch.sessionId,
          replyId: launch.replyId || undefined,
        });
      }
      if (loadPairing()) {
        setConnectSeq((n) => (n === 0 ? 1 : n));
      }
    };

    const drainPendingLaunch = () => {
      getPendingPushLaunch()?.then(
        ({ pending }) => {
          if (pending) handleLaunch(pending);
        },
        () => {},
      );
    };

    drainPendingLaunch();
    getPushStatus()?.then(
      (status) => {
        if (status.token) setPushToken(status.token);
        if (status.configured && status.permission === "granted") {
          registerPush()?.then(
            (reg) => {
              if (reg.token) {
                setPushToken(reg.token);
                phoneActions.appendLog(state, "fcm push token ready");
              }
            },
            (err) => phoneActions.appendLog(state, `fcm register error: ${err}`),
          );
        }
      },
      () => {},
    );

    const tokenHandle = onPushToken((token) => {
      setPushToken(token);
      phoneActions.appendLog(state, "fcm push token refreshed");
    });
    // Use pushOpened as a wakeup signal and consume the single pending launch atomically.
    const openHandle = onPushOpened(() => drainPendingLaunch());
    return () => {
      void tokenHandle?.remove();
      void openHandle?.remove();
    };
  }, [state]);

  // Automatically push the device's FCM token to desktop vii once the paired RPC channel is open.
  useEffect(() => {
    if (!rpcClient || !state.rpcReady || !pushToken) return;
    const prev = lastSyncedPushRef.current;
    if (prev && prev.client === rpcClient && prev.token === pushToken) return;
    lastSyncedPushRef.current = { client: rpcClient, token: pushToken };
    rpcClient.registerPushToken(pushToken).then(
      () => phoneActions.appendLog(state, "fcm token synced to desktop"),
      (err) => {
        if (lastSyncedPushRef.current?.client === rpcClient) {
          lastSyncedPushRef.current = null;
        }
        phoneActions.appendLog(state, `fcm token sync failed: ${err}`);
      },
    );
  }, [rpcClient, state, state.rpcReady, pushToken]);

  useEffect(() => {
    if (!pendingPushTarget || !state.synced) return;
    if (state.sessionsById.has(pendingPushTarget.sessionId)) {
      phoneActions.selectSession(state, pendingPushTarget.sessionId);
      if (pendingPushTarget.replyId) {
        setPendingPlayReply({
          sessionId: pendingPushTarget.sessionId,
          replyId: pendingPushTarget.replyId,
        });
      }
      setPendingPushTarget(null);
    }
  }, [pendingPushTarget, state, state.synced, state.sessionsById.size]);

  useEffect(() => {
    if (connectSeq === 0) return;
    let disposed = false;
    const retryTimers = new Map<string, ReturnType<typeof setTimeout>>();
    const clearChannelRetry = (key: string) => {
      const timer = retryTimers.get(key);
      if (timer !== undefined) {
        clearTimeout(timer);
        retryTimers.delete(key);
      }
    };
    const scheduleChannelRetry = (key: string, reopen: () => void) => {
      clearChannelRetry(key);
      retryTimers.set(
        key,
        setTimeout(() => {
          retryTimers.delete(key);
          if (!disposed && state.linkStatus === "connected") reopen();
        }, 1500),
      );
    };
    const log = (line: string) => phoneActions.appendLog(state, line);
    phoneActions.setRejectionError(state, "");
    const handle = startPhone(pairingOffer, {
      log,
      onSignalingStatus: (s) => phoneActions.setSignalingStatus(state, s),
      onLinkStatus: (s) => phoneActions.setLinkStatus(state, s),
      onRejected: (message) => phoneActions.setRejectionError(state, message),
      onRejectionCleared: () => phoneActions.setRejectionError(state, ""),
      onDataChannel: (channel) => {
        if (disposed) return;
        if (channel.label === AGENT_SYNC_CHANNEL) {
          clearChannelRetry(AGENT_SYNC_CHANNEL);
          // Preserve cached roster during reconnect so SessionDetail stays mounted while
          // recording offline across a Wi-Fi -> cellular handoff.
          controlRef.current?.close(false);
          const control = new AgentControlLink(channel, state, log, () => {
            if (disposed || controlRef.current !== control) return;
            scheduleChannelRetry(AGENT_SYNC_CHANNEL, () =>
              sessionHandleRef.current?.reopenAgentSyncChannel(),
            );
          });
          controlRef.current = control;
          return;
        }
        if (channel.label === RPC_CHANNEL) {
          clearChannelRetry(RPC_CHANNEL);
          rpcRef.current?.close();
          const transport = dataChannelRpcTransport(channel);
          const client = new AgentRpcClient(transport, () => {
            if (disposed || rpcRef.current !== client) return;
            phoneActions.setRpcReady(state, false);
            scheduleChannelRetry(RPC_CHANNEL, () =>
              sessionHandleRef.current?.reopenRpcChannel(),
            );
          });
          rpcRef.current = client;
          setRpcClient(client);
          if (channel.readyState === "open") {
            phoneActions.setRpcReady(state, true);
          } else {
            channel.addEventListener("open", () => {
              if (!disposed && rpcRef.current === client) phoneActions.setRpcReady(state, true);
            });
          }
          return;
        }
        if (channel.label === BLOBS_CHANNEL) {
          clearChannelRetry(BLOBS_CHANNEL);
          blobRemoteRef.current?.close();
          const transport = dataChannelBlobTransport(channel);
          const remote = new DataChannelFileStoreAdapter(transport);
          blobRemoteRef.current = remote;
          const local = localCacheRef.current ?? new InMemoryFileStoreAdapter();
          const wrapped: FileStoreAdapter = new CachedFileStoreAdapter(local, remote);
          setFileStore(wrapped);
          const prevOnClose = transport.onClose;
          transport.onClose = () => {
            prevOnClose?.();
            if (disposed || blobRemoteRef.current !== remote) return;
            setFileStore(null);
            scheduleChannelRetry(BLOBS_CHANNEL, () =>
              sessionHandleRef.current?.reopenBlobsChannel(),
            );
          };
          return;
        }
        const chatSessionId = parseChatChannelLabel(channel.label);
        if (chatSessionId && state.selectedSessionId === chatSessionId) {
          clearChannelRetry("chat");
          chatLinkRef.current?.close();
          const next = SessionChatLink.fromDataChannel(chatSessionId, channel, log, () => {
            if (disposed || chatLinkRef.current !== next) return;
            scheduleChannelRetry("chat", () => {
              if (state.selectedSessionId === chatSessionId) {
                sessionHandleRef.current?.openChatChannel(chatSessionId);
              }
            });
          });
          chatLinkRef.current = next;
          setActiveChatLink(next);
        }
      },
    });
    sessionHandleRef.current = handle;
    setSessionHandle(handle);
    return () => {
      disposed = true;
      for (const timer of retryTimers.values()) clearTimeout(timer);
      retryTimers.clear();
      handle.stop();
      sessionHandleRef.current = null;
      setSessionHandle(null);
      controlRef.current?.close();
      controlRef.current = null;
      rpcRef.current?.close();
      rpcRef.current = null;
      setRpcClient(null);
      phoneActions.setRpcReady(state, false);
      blobRemoteRef.current?.close();
      blobRemoteRef.current = null;
      setFileStore(null);
      chatLinkRef.current?.close();
      chatLinkRef.current = null;
      setActiveChatLink(null);
    };
  }, [connectSeq, state]);

  const selectedSession = state.selectedSession;
  const selectedSessionId = selectedSession?.id ?? null;
  const selectedHasHistory = selectedSession?.has_history ?? false;
  const inSession = Boolean(selectedSession && !state.showSettings);
  const focusedSessionId = inSession ? selectedSessionId : null;

  // Track document visibility and probe signaling/link health on foreground resume or network switch.
  useEffect(() => {
    const onVisibility = () => {
      const visible = !document.hidden;
      setDocumentVisible(visible);
      if (visible) sessionHandleRef.current?.probe("resume");
    };
    const onOnline = () => sessionHandleRef.current?.probe("network");
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("online", onOnline);
    const resumeHandle = onAppResumed(() => sessionHandleRef.current?.probe("resume"));
    const networkHandle = onNetworkChanged(() => sessionHandleRef.current?.probe("network"));
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("online", onOnline);
      void resumeHandle?.remove();
      void networkHandle?.remove();
    };
  }, []);

  // Report live playback readiness + focused session to desktop. Allow locked-screen live playback
  // only while inside a session with active Voice mode (autoSpeak or dictating); muted locked chats
  // report foreground=false so desktop falls back to FCM notifications.
  const voiceBackgroundLive =
    inSession &&
    (state.autoSpeak || state.startingDictation || state.listening || state.transcribing);
  const canPlayLiveAudio =
    (documentVisible || voiceBackgroundLive) && state.synced && Boolean(fileStore);
  useEffect(() => {
    if (!rpcClient || !state.rpcReady) return;
    rpcClient.setActiveSession(focusedSessionId, canPlayLiveAudio).catch(() => {});
  }, [rpcClient, state.rpcReady, focusedSessionId, canPlayLiveAudio]);

  // Never let audio bleed across sessions when navigating away or switching chats.
  useEffect(() => {
    playback.stopForSessionSwitch(focusedSessionId);
    if (pendingPlayReply && focusedSessionId !== pendingPlayReply.sessionId) {
      setPendingPlayReply(null);
    }
  }, [playback, focusedSessionId, pendingPlayReply]);

  // Play an explicit reply requested by tapping a phone notification once blobs + entity sync,
  // with a bounded timeout so an evicted clip cannot wedge autoplay.
  const pendingPushReply = pendingPlayReply
    ? state.voiceRepliesById.get(pendingPlayReply.replyId) ?? null
    : null;
  useEffect(() => {
    if (!pendingPlayReply) return;
    if (focusedSessionId !== pendingPlayReply.sessionId) {
      setPendingPlayReply(null);
      return;
    }
    if (pendingPushReply && fileStore) {
      setPendingPlayReply(null);
      void playback.playReply(pendingPushReply);
      return;
    }
    if (!state.synced) return;
    const timer = window.setTimeout(() => {
      setPendingPlayReply((current) => {
        if (!current || current.replyId !== pendingPlayReply.replyId) return current;
        phoneActions.setVoiceError(state, "Voice clip is no longer cached on desktop.");
        return null;
      });
    }, 3000);
    return () => window.clearTimeout(timer);
  }, [pendingPlayReply, pendingPushReply, fileStore, focusedSessionId, state, state.synced, playback]);

  // Auto-play newly arrived unplayed voice replies for the active foreground session
  // and forward newly streamed chunks to an active playback session.
  const voiceRepliesSignature = Array.from(state.voiceRepliesById.values())
    .map((r) => `${r.id}:${r.status}:${r.played ? 1 : 0}:${r.chunks.length}`)
    .join("|");
  useEffect(() => {
    if (!focusedSessionId || !canPlayLiveAudio) return;
    if (pendingPlayReply && pendingPlayReply.sessionId === focusedSessionId) return;
    playback.handleSyncedReplies(
      Array.from(state.voiceRepliesById.values()),
      focusedSessionId,
      state.autoSpeak,
      state.listening,
    );
  }, [
    playback,
    focusedSessionId,
    canPlayLiveAudio,
    pendingPlayReply,
    state.autoSpeak,
    state.listening,
    voiceRepliesSignature,
    state.voiceRepliesById,
  ]);

  // Open a per-session chat data channel on demand when viewing a history-capable session.
  useEffect(() => {
    if (!selectedSessionId || !selectedHasHistory) {
      chatLinkRef.current?.close();
      chatLinkRef.current = null;
      setActiveChatLink(null);
      return;
    }
    sessionHandleRef.current?.openChatChannel(selectedSessionId);
    return () => {
      sessionHandleRef.current?.closeChatChannel(selectedSessionId);
      chatLinkRef.current?.close();
      chatLinkRef.current = null;
      setActiveChatLink(null);
    };
  }, [selectedSessionId, selectedHasHistory]);

  const handleSendPrompt = async (
    sessionId: string,
    text: string,
    attachments?: MediaRef[],
    options?: { voice?: boolean; interruptedTail?: string; clientMessageId?: string },
  ): Promise<void> => {
    phoneActions.setRpcError(state, "");
    const rpc = rpcRef.current;
    if (!rpc) {
      const err = new Error("Not connected to desktop");
      phoneActions.setRpcError(state, err.message);
      throw err;
    }
    try {
      await rpc.sendPrompt(sessionId, text, attachments, options);
    } catch (err: any) {
      phoneActions.setRpcError(state, String(err?.message || err));
      throw err;
    }
  };

  const handleCancelTurn = (sessionId: string) => {
    phoneActions.setRpcError(state, "");
    rpcRef.current?.cancelTurn(sessionId).catch((err) => {
      phoneActions.setRpcError(state, String(err.message || err));
    });
  };

  const handleDecidePermission = (
    permissionId: string,
    decision: "approve" | "deny",
    note: string,
  ) => {
    phoneActions.setRpcError(state, "");
    phoneActions.markPermissionDecided(state, permissionId);
    rpcRef.current?.resolvePermission(permissionId, decision, note).catch((err) => {
      phoneActions.unmarkPermissionDecided(state, permissionId);
      phoneActions.setRpcError(state, String(err.message || err));
    });
  };

  const handleCreateSession = async (opts: CreateSessionOptions) => {
    const rpc = rpcRef.current;
    if (!rpc) {
      setCreateError("Not connected to desktop");
      return;
    }
    setCreateError("");
    setCreatingChat(true);
    try {
      const res = await rpc.createSession(opts);
      phoneActions.setShowNewChat(state, false);
      if (res?.session_id) {
        phoneActions.selectSession(state, res.session_id);
      }
    } catch (err: any) {
      setCreateError(String(err?.message || err));
    } finally {
      setCreatingChat(false);
    }
  };

  const canGoBack =
    Boolean(state.lightboxImage) ||
    state.showAttachTray ||
    (state.showSettings && state.paired) ||
    state.showNewChat ||
    Boolean(state.selectedSessionId);

  // Sync Android system back handling with in-app navigation depth.
  useEffect(() => {
    setCanGoBack(canGoBack)?.catch(() => {});
  }, [canGoBack]);

  useEffect(() => {
    const popNavigation = () => {
      if (state.lightboxImage) {
        phoneActions.closeLightbox(state);
      } else if (state.showAttachTray) {
        phoneActions.setShowAttachTray(state, false);
      } else if (state.showSettings && state.paired) {
        phoneActions.setShowSettings(state, false);
      } else if (state.showNewChat) {
        phoneActions.setShowNewChat(state, false);
      } else if (state.selectedSessionId) {
        phoneActions.selectSession(state, null);
      }
    };
    const handle = onBackButton(popNavigation);
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && (state.lightboxImage || state.showAttachTray)) {
        popNavigation();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      void handle?.remove();
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [state]);

  return (
    <main className={`app-shell ${inSession ? "in-session" : ""}`}>
      {state.lightboxImage && (
        <div
          className="lightbox"
          role="dialog"
          aria-modal="true"
          onClick={() => phoneActions.closeLightbox(state)}
        >
          <button
            type="button"
            className="lightbox-close"
            aria-label="Close image"
            onClick={(e) => {
              e.stopPropagation();
              phoneActions.closeLightbox(state);
            }}
          >
            ×
          </button>
          <img
            src={state.lightboxImage.src}
            alt={state.lightboxImage.alt || "Preview"}
            onClick={(e) => e.stopPropagation()}
          />
        </div>
      )}
      {state.showSettings ? (
        <SettingsView
          state={state}
          onPushToken={(token) => setPushToken(token)}
          onPair={(text) => {
            setPairingOffer(text);
            phoneActions.setPaired(state, true);
            phoneActions.setShowSettings(state, false);
            setConnectSeq((n) => n + 1);
          }}
          onForget={() => {
            forgetPairing();
            setPairingOffer("");
            setConnectSeq(0);
            void pendingQueue.clearAll();
            phoneActions.resetForForget(state);
          }}
        />
      ) : selectedSession ? (
        <SessionDetail
          state={state}
          session={selectedSession}
          chatLink={activeChatLink}
          rpcClient={rpcClient}
          fileStore={fileStore}
          sessionHandle={sessionHandle}
          playback={playback}
          pendingQueue={pendingQueue}
          onSend={(text, attachments, options) =>
            handleSendPrompt(selectedSession.id, text, attachments, options)
          }
          onCancel={() => handleCancelTurn(selectedSession.id)}
          onDecide={handleDecidePermission}
        />
      ) : (
        <>
          <header className="topbar">
            <div className="brand">
              <span className={`dot ${state.dotClass}`} />
              <span>Vii</span>
              <span className="muted">{state.statusLabel}</span>
              {state.pendingPermissions.length > 0 && (
                <span className="pill inputNeeded">
                  {state.pendingPermissions.length} pending
                </span>
              )}
              {state.pendingDictations.length > 0 && (
                <span className="pill inputNeeded">
                  {state.pendingDictations.length} voice queued
                </span>
              )}
            </div>
            <div className="row" style={{ gap: 6 }}>
              {state.synced && (
                <button
                  className="primary"
                  style={{ padding: "6px 11px", fontSize: 13 }}
                  disabled={!state.rpcReady}
                  onClick={() => {
                    setCreateError("");
                    phoneActions.setShowNewChat(state, !state.showNewChat);
                  }}
                >
                  {state.showNewChat ? "Cancel" : "+ New"}
                </button>
              )}
              <button
                className="ghost"
                onClick={() => phoneActions.setShowSettings(state, true)}
              >
                Settings
              </button>
            </div>
          </header>

          {state.showNewChat && (
            <NewChatSheet
              settings={state.agentSettings}
              rpcReady={state.rpcReady}
              busy={creatingChat}
              error={createError}
              onCreate={handleCreateSession}
              onCancel={() => phoneActions.setShowNewChat(state, false)}
            />
          )}

          <div>
            {state.pendingPermissions.map((perm) => {
              const owner = state.sessionsById.get(perm.session_id);
              return (
                <div key={perm.id} style={{ marginBottom: 10 }}>
                  <PermissionCard
                    permission={perm}
                    sessionTitle={owner?.title || "Agent session"}
                    decided={state.decidedPermissionIds.has(perm.id)}
                    disabled={!state.synced || !state.rpcReady || !(owner?.can_approve ?? true)}
                    onDecide={handleDecidePermission}
                  />
                </div>
              );
            })}

            {state.rpcError && (
              <p className="muted" style={{ color: "var(--red)" }}>
                {state.rpcError}
              </p>
            )}

            {!state.synced && loadPairing() && (
              <section className={`card ${state.rejectionError ? "error-card" : ""}`}>
                {state.rejectionError ? (
                  <>
                    <div className="error-banner">{state.rejectionError}</div>
                    <div className="row" style={{ marginBottom: 8 }}>
                      <button
                        type="button"
                        className="primary"
                        style={{ padding: "7px 12px", fontSize: 13 }}
                        onClick={() => phoneActions.setShowSettings(state, true)}
                      >
                        Open Settings
                      </button>
                      <button
                        type="button"
                        className="ghost"
                        onClick={() => sessionHandleRef.current?.probe("resume")}
                      >
                        Retry
                      </button>
                    </div>
                  </>
                ) : (
                  <div className="muted">Connecting to desktop…</div>
                )}
                <pre className="log">{state.lines.slice(-8).join("\n") || "Starting…"}</pre>
              </section>
            )}
            {state.synced && (
              <SessionRoster
                sessionsByWorkspace={state.sessionsByWorkspace}
                pendingPermissions={state.pendingPermissions}
                unreadVoiceCounts={state.unplayedVoiceCountsBySession}
                selectedSessionId={state.selectedSessionId}
                onSelect={(id) => phoneActions.selectSession(state, id)}
                emptyMessage="No active agent sessions on the desktop."
              />
            )}
          </div>
        </>
      )}
    </main>
  );
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App state={appState} />
  </StrictMode>,
);
