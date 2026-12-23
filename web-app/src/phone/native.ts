// TypeScript bridge to the Android Vii native plugins over SivkitBridge.
// All calls gracefully no-op in a plain desktop browser where the native host is absent.

import {
  hasSivkitHost,
  type ListenerHandle,
  onBackButton as bridgeOnBackButton,
  setCanGoBack as bridgeSetCanGoBack,
  sivkitBridge,
} from "sivkit/platform/androidBridge";

export type { ListenerHandle };

export type AudioDeviceKind = "phone" | "speaker" | "headphones";
export type AudioDevice = { id: number; kind: AudioDeviceKind; name: string };
export type AudioDevices = { devices: AudioDevice[]; current: number };
export type MusicMode = "pause" | "duck" | "off";
export type AudioCueKind =
  | "record_start"
  | "record_pause"
  | "queued_offline"
  | "send"
  | "discard"
  | "interrupt"
  | "reply"
  | "other"
  | "working_pulse"
  | "connection_lost"
  | "connection_restored"
  | "error";
export type VolumeKeyEvent = { key: "up" | "down"; source?: string };

export type PushPermission = "granted" | "prompt" | "denied";
export type PushStatus = {
  configured: boolean;
  permission: PushPermission;
  token: string | null;
};
export type PushLaunch = {
  type: string;
  action: string;
  sessionId: string;
  callId: string;
  replyId?: string;
  title: string;
  body: string;
};

const VOICE = "ViiVoice";
const PUSH = "ViiPush";

export const hasNativeVoice = (): boolean => hasSivkitHost();
export const hasNativePush = (): boolean => hasSivkitHost();

const callVoice = <T = void>(
  method: string,
  args: Record<string, unknown> = {},
  timeoutMs?: number,
): Promise<T> | undefined =>
  hasSivkitHost() ? sivkitBridge.call<T>(VOICE, method, args, timeoutMs) : undefined;

const callPush = <T = void>(
  method: string,
  args: Record<string, unknown> = {},
  timeoutMs?: number,
): Promise<T> | undefined =>
  hasSivkitHost() ? sivkitBridge.call<T>(PUSH, method, args, timeoutMs) : undefined;

// Runtime permission prompts may take arbitrary user time, so disable RPC timeout on them.
export const startListening = () => callVoice("startListening", {}, 0);
export const stopListening = () => callVoice("stopListening");
export const cancelListening = () => callVoice("cancelListening");
export const speak = (id: string, text: string) => callVoice("speak", { id, text });
export const stopSpeaking = () => callVoice("stopSpeaking");
export type WavStartEvent = {
  id: string;
  prepMs: number;
  gapMs: number;
  chained: boolean;
};

export const playWavNative = (
  id: string,
  wavBase64: string,
  rate: number,
  musicMode: MusicMode,
  expectMore = false,
) => callVoice<{ started?: boolean; queued?: boolean; prepMs?: number; cancelled?: boolean }>(
  "playWav",
  { id, wavBase64, rate, musicMode, expectMore },
  30_000,
);
export const enqueueWavNative = (
  id: string,
  wavBase64: string,
  rate: number,
  musicMode: MusicMode,
  expectMore = false,
) => callVoice<{
  started?: boolean;
  queued?: boolean;
  chained?: boolean;
  prepMs?: number;
  cancelled?: boolean;
}>(
  "enqueueWav",
  { id, wavBase64, rate, musicMode, expectMore },
  30_000,
);
export const setWavStreamExpectingMoreNative = (expectMore: boolean) =>
  callVoice("setWavStreamExpectingMore", { expectMore });
export const setWavPlaybackRateNative = (rate: number) =>
  callVoice("setWavPlaybackRate", { rate });
export const stopWavNative = () => callVoice<{ positionMs?: number }>("stopWav");
export const playCueNative = (kind: AudioCueKind, haptic = true, sound = true) =>
  callVoice("playCue", { kind, haptic, sound });
export const setVolumeKeysEnabled = (enabled: boolean) =>
  callVoice("setVolumeKeysEnabled", { enabled });
export const adjustMediaVolume = (direction: 1 | -1) =>
  callVoice("adjustMediaVolume", { direction });
export const acquireDictationFocus = (mode: MusicMode) =>
  callVoice("acquireDictationFocus", { mode });
export const releaseDictationFocus = () => callVoice("releaseDictationFocus");
export const audioDevices = () => callVoice<AudioDevices>("audioDevices");
export const setAudioDevice = (id: number) => callVoice("setAudioDevice", { id });
export const setInSession = (active: boolean, title?: string, holdWakeLock = false) =>
  callVoice("setInSession", { active, title: title ?? "", holdWakeLock });

export const onSttPartial = (cb: (text: string) => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "sttPartial", (d: { text?: string }) => cb(d.text ?? ""));

export const onSttResult = (cb: (text: string) => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "sttResult", (d: { text?: string }) => cb(d.text ?? ""));

export const onSttState = (
  cb: (state: { listening: boolean; error?: string }) => void,
): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "sttState", (d: { listening?: boolean; error?: string }) =>
    cb({ listening: Boolean(d.listening), error: d.error }),
  );

export const onTtsStart = (cb: (id: string) => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "ttsStart", (d: { id?: string }) => {
    if (d.id) cb(d.id);
  });

export const onTtsDone = (cb: (id: string) => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "ttsDone", (d: { id?: string }) => {
    if (d.id) cb(d.id);
  });

export const onTtsError = (cb: (id: string) => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "ttsError", (d: { id?: string }) => {
    if (d.id) cb(d.id);
  });

export const onAudioDevicesChanged = (cb: () => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "audioDevicesChanged", cb);

export const onAppResumed = (cb: () => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "appResumed", cb);

export const onNetworkChanged = (cb: () => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "networkChanged", cb);

export const onWavStarted = (
  cb: (payload: WavStartEvent) => void,
): ListenerHandle | undefined =>
  sivkitBridge.addListener(
    VOICE,
    "wavStarted",
    (d: { id?: string; prepMs?: number; gapMs?: number; chained?: boolean }) => {
      if (d.id) {
        cb({
          id: d.id,
          prepMs: Number(d.prepMs ?? 0),
          gapMs: Number(d.gapMs ?? 0),
          chained: Boolean(d.chained),
        });
      }
    },
  );

export const onWavEnded = (cb: (id: string) => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "wavEnded", (d: { id?: string }) => {
    if (d.id) cb(d.id);
  });

export const onWavError = (
  cb: (payload: { id: string; error: string }) => void,
): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "wavError", (d: { id?: string; error?: string }) => {
    if (d.id) cb({ id: d.id, error: d.error ?? "Audio playback failed" });
  });

export const onVolumeKey = (cb: (event: VolumeKeyEvent) => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(VOICE, "volumeKey", (d: { key?: string; source?: string }) => {
    if (d.key === "up" || d.key === "down") {
      cb({ key: d.key, source: d.source });
    }
  });

export const getPushStatus = () => callPush<PushStatus>("getStatus");
export const registerPush = () => callPush<PushStatus>("register", {}, 0);
export const getPendingPushLaunch = () =>
  callPush<{ pending: PushLaunch | null }>("getPendingLaunch");
export const dismissIncomingCall = () => callPush("dismissCall");

export const onPushToken = (cb: (token: string) => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(PUSH, "pushToken", (d: { token?: string }) => {
    if (d.token) cb(d.token);
  });

export const onPushOpened = (cb: (launch: PushLaunch) => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(PUSH, "pushOpened", (d: PushLaunch) => {
    if (d?.type) cb(d);
  });

export const onPushReceived = (cb: (launch: PushLaunch) => void): ListenerHandle | undefined =>
  sivkitBridge.addListener(PUSH, "pushReceived", (d: PushLaunch) => {
    if (d?.type) cb(d);
  });

export const setCanGoBack = (enabled: boolean) => bridgeSetCanGoBack(enabled);
export const onBackButton = (cb: () => void): ListenerHandle | undefined => bridgeOnBackButton(cb);
