import { type LinkStatus, PeerLink, type Signal } from "sivkit/peers/peerLink";

export const AGENT_SYNC_CHANNEL = "agent-sync";
export const RPC_CHANNEL = "rpc";
export const BLOBS_CHANNEL = "blobs";
export const CHAT_CHANNEL_PREFIX = "chat:";

export function chatChannelLabel(sessionId: string): string {
  return `${CHAT_CHANNEL_PREFIX}${sessionId}`;
}

export function parseChatChannelLabel(label: string): string | null {
  if (!label.startsWith(CHAT_CHANNEL_PREFIX)) return null;
  const sessionId = label.slice(CHAT_CHANNEL_PREFIX.length);
  return sessionId.length > 0 ? sessionId : null;
}

export type DataLink = {
  start: (force?: boolean) => void;
  connected: () => boolean;
  receive: (signal: Signal) => void;
  openDataChannel: (label: string) => RTCDataChannel | null;
  closeDataChannel: (label: string) => void;
  setAudioTrack: (track: MediaStreamTrack | null) => Promise<boolean>;
  close: () => void;
};

export type DataLinkOptions = {
  send: (signal: Signal) => void;
  log: (line: string) => void;
  getIceServers?: () => Promise<RTCIceServer[]>;
  onDataChannel: (channel: RTCDataChannel) => void;
  onTrack?: (track: MediaStreamTrack) => void;
  onStatus?: (status: LinkStatus) => void;
  // Calling side pre-negotiates a sendonly audio transceiver without opening the mic yet.
  sendAudio?: boolean;
};

const FALLBACK_ICE_SERVERS: RTCIceServer[] = [{ urls: "stun:stun.l.google.com:19302" }];

// WebRTC link carrying named sivkit store-sync + JSON-RPC data channels and an optional
// lazy-attached phone -> desktop audio track (no mic required at startup).
export function createDataLink(options: DataLinkOptions): DataLink {
  const fail = (error: unknown) => options.log(`error: ${error}`);
  let currentAudioTrack: MediaStreamTrack | null = null;
  // Chromium pumps remote WebRTC audio tracks into Web Audio only while an <audio> element plays
  // them; muting keeps phone audio silent on desktop speakers.
  const player = options.onTrack ? new Audio() : null;
  if (player) player.muted = true;

  const link = new PeerLink({
    send: options.send,
    log: options.log,
    getIceServers: async () => {
      const discovered = options.getIceServers ? await options.getIceServers() : [];
      if (discovered.length > 0) return discovered;
      options.log("using fallback STUN server");
      return FALLBACK_ICE_SERVERS;
    },
    onStatus: (status) => {
      options.log(`link ${status}`);
      options.onStatus?.(status);
    },
    onTrack: options.onTrack
      ? (track) => {
          if (player) {
            player.srcObject = new MediaStream([track]);
            player.play().catch(fail);
          }
          options.log(`receiving ${track.kind} track`);
          options.onTrack?.(track);
        }
      : undefined,
    onDataChannel: options.onDataChannel,
  });

  async function start(force = false) {
    // XMPP can reconnect while the peer connection is still up.
    if (!force && link.connected) return;
    const tracks = options.sendAudio
      ? [
          currentAudioTrack && currentAudioTrack.readyState === "live"
            ? currentAudioTrack
            : ("audio" as const),
        ]
      : [];
    await link.call(tracks, [AGENT_SYNC_CHANNEL, RPC_CHANNEL, BLOBS_CHANNEL]);
  }

  return {
    start: (force = false) => void start(force).catch(fail),
    connected: () => link.connected,
    receive: (signal) => void link.receive(signal).catch(fail),
    openDataChannel: (label) => link.openDataChannel(label),
    closeDataChannel: (label) => link.closeDataChannel(label),
    setAudioTrack: (track) => {
      currentAudioTrack = track;
      return link.setTrack("audio", track);
    },
    close: () => {
      currentAudioTrack = null;
      if (player) player.srcObject = null;
      link.close();
    },
  };
}
