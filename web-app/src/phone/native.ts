// TypeScript bridge to the Android ViiVoice Capacitor plugin.
// All calls gracefully no-op in a plain desktop browser where the plugin is absent.

export type AudioDeviceKind = "phone" | "speaker" | "headphones";
export type AudioDevice = { id: number; kind: AudioDeviceKind; name: string };
export type AudioDevices = { devices: AudioDevice[]; current: number };
export type MusicMode = "pause" | "duck" | "off";
export type ListenerHandle = { remove: () => Promise<void> | void };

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
  title: string;
  body: string;
};

type ViiVoiceNative = {
  startListening: () => Promise<void>;
  stopListening: () => Promise<void>;
  cancelListening: () => Promise<void>;
  speak: (options: { id: string; text: string }) => Promise<void>;
  stopSpeaking: () => Promise<void>;
  acquireDictationFocus: (options: { mode: MusicMode }) => Promise<void>;
  releaseDictationFocus: () => Promise<void>;
  audioDevices: () => Promise<AudioDevices>;
  setAudioDevice: (options: { id: number }) => Promise<void>;
  setInSession: (options: { active: boolean; title?: string }) => Promise<void>;
  addListener: (event: string, listener: (data: any) => void) => ListenerHandle;
};

type ViiPushNative = {
  getStatus: () => Promise<PushStatus>;
  register: () => Promise<PushStatus>;
  getPendingLaunch: () => Promise<{ pending: PushLaunch | null }>;
  dismissCall: () => Promise<void>;
  addListener: (event: string, listener: (data: any) => void) => ListenerHandle;
};

type ViiNavNative = {
  setCanGoBack: (options: { enabled: boolean }) => Promise<void>;
  addListener: (event: string, listener: (data: any) => void) => ListenerHandle;
};

declare global {
  interface Window {
    Capacitor?: {
      Plugins?: { ViiVoice?: ViiVoiceNative; ViiPush?: ViiPushNative; ViiNav?: ViiNavNative };
    };
  }
}

const plugin = (): ViiVoiceNative | undefined => window.Capacitor?.Plugins?.ViiVoice;
const pushPlugin = (): ViiPushNative | undefined => window.Capacitor?.Plugins?.ViiPush;
const navPlugin = (): ViiNavNative | undefined => window.Capacitor?.Plugins?.ViiNav;

export const hasNativeVoice = (): boolean => Boolean(plugin());
export const hasNativePush = (): boolean => Boolean(pushPlugin());

export const startListening = () => plugin()?.startListening();
export const stopListening = () => plugin()?.stopListening();
export const cancelListening = () => plugin()?.cancelListening();
export const speak = (id: string, text: string) => plugin()?.speak({ id, text });
export const stopSpeaking = () => plugin()?.stopSpeaking();
export const acquireDictationFocus = (mode: MusicMode) =>
  plugin()?.acquireDictationFocus({ mode });
export const releaseDictationFocus = () => plugin()?.releaseDictationFocus();
export const audioDevices = () => plugin()?.audioDevices();
export const setAudioDevice = (id: number) => plugin()?.setAudioDevice({ id });
export const setInSession = (active: boolean, title?: string) =>
  plugin()?.setInSession({ active, title });

export const onSttPartial = (cb: (text: string) => void): ListenerHandle | undefined =>
  plugin()?.addListener("sttPartial", (d: { text?: string }) => cb(d.text ?? ""));

export const onSttResult = (cb: (text: string) => void): ListenerHandle | undefined =>
  plugin()?.addListener("sttResult", (d: { text?: string }) => cb(d.text ?? ""));

export const onSttState = (
  cb: (state: { listening: boolean; error?: string }) => void,
): ListenerHandle | undefined =>
  plugin()?.addListener("sttState", (d: { listening?: boolean; error?: string }) =>
    cb({ listening: Boolean(d.listening), error: d.error }),
  );

export const onTtsStart = (cb: (id: string) => void): ListenerHandle | undefined =>
  plugin()?.addListener("ttsStart", (d: { id?: string }) => {
    if (d.id) cb(d.id);
  });

export const onTtsDone = (cb: (id: string) => void): ListenerHandle | undefined =>
  plugin()?.addListener("ttsDone", (d: { id?: string }) => {
    if (d.id) cb(d.id);
  });

export const onTtsError = (cb: (id: string) => void): ListenerHandle | undefined =>
  plugin()?.addListener("ttsError", (d: { id?: string }) => {
    if (d.id) cb(d.id);
  });

export const onAudioDevicesChanged = (cb: () => void): ListenerHandle | undefined =>
  plugin()?.addListener("audioDevicesChanged", cb);

export const getPushStatus = () => pushPlugin()?.getStatus();
export const registerPush = () => pushPlugin()?.register();
export const getPendingPushLaunch = () => pushPlugin()?.getPendingLaunch();
export const dismissIncomingCall = () => pushPlugin()?.dismissCall();

export const onPushToken = (cb: (token: string) => void): ListenerHandle | undefined =>
  pushPlugin()?.addListener("pushToken", (d: { token?: string }) => {
    if (d.token) cb(d.token);
  });

export const onPushOpened = (cb: (launch: PushLaunch) => void): ListenerHandle | undefined =>
  pushPlugin()?.addListener("pushOpened", (d: PushLaunch) => {
    if (d?.type) cb(d);
  });

export const onPushReceived = (cb: (launch: PushLaunch) => void): ListenerHandle | undefined =>
  pushPlugin()?.addListener("pushReceived", (d: PushLaunch) => {
    if (d?.type) cb(d);
  });

export const setCanGoBack = (enabled: boolean) => navPlugin()?.setCanGoBack({ enabled });
export const onBackButton = (cb: () => void): ListenerHandle | undefined =>
  navPlugin()?.addListener("backButton", () => cb());
