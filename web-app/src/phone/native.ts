// TypeScript bridge to the Android ViiVoice Capacitor plugin.
// All calls gracefully no-op in a plain desktop browser where the plugin is absent.

export type AudioDeviceKind = "phone" | "speaker" | "headphones";
export type AudioDevice = { id: number; kind: AudioDeviceKind; name: string };
export type AudioDevices = { devices: AudioDevice[]; current: number };
export type ListenerHandle = { remove: () => Promise<void> | void };

type ViiVoiceNative = {
  startListening: () => Promise<void>;
  stopListening: () => Promise<void>;
  cancelListening: () => Promise<void>;
  speak: (options: { id: string; text: string }) => Promise<void>;
  stopSpeaking: () => Promise<void>;
  audioDevices: () => Promise<AudioDevices>;
  setAudioDevice: (options: { id: number }) => Promise<void>;
  setInSession: (options: { active: boolean; title?: string }) => Promise<void>;
  addListener: (event: string, listener: (data: any) => void) => ListenerHandle;
};

declare global {
  interface Window {
    Capacitor?: { Plugins?: { ViiVoice?: ViiVoiceNative } };
  }
}

const plugin = (): ViiVoiceNative | undefined => window.Capacitor?.Plugins?.ViiVoice;

export const hasNativeVoice = (): boolean => Boolean(plugin());

export const startListening = () => plugin()?.startListening();
export const stopListening = () => plugin()?.stopListening();
export const cancelListening = () => plugin()?.cancelListening();
export const speak = (id: string, text: string) => plugin()?.speak({ id, text });
export const stopSpeaking = () => plugin()?.stopSpeaking();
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
