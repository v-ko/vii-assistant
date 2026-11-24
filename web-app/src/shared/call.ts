import { type LinkStatus, PeerLink, type Signal } from "sivkit/peers/peerLink";

export const AGENT_SYNC_CHANNEL = "agent-sync";

export type DataLink = {
  start: () => void;
  receive: (signal: Signal) => void;
  close: () => void;
};

export type DataLinkOptions = {
  send: (signal: Signal) => void;
  log: (line: string) => void;
  getIceServers?: () => Promise<RTCIceServer[]>;
  onDataChannel: (channel: RTCDataChannel) => void;
  onStatus?: (status: LinkStatus) => void;
};

const FALLBACK_ICE_SERVERS: RTCIceServer[] = [{ urls: "stun:stun.l.google.com:19302" }];

// Data-only WebRTC link carrying the named sivkit store-sync channel (no audio tracks).
export function createDataLink(options: DataLinkOptions): DataLink {
  const fail = (error: unknown) => options.log(`error: ${error}`);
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
    onDataChannel: options.onDataChannel,
  });

  async function start() {
    // XMPP can reconnect while the peer connection is still up.
    if (link.connected) return;
    await link.call([], [AGENT_SYNC_CHANNEL]);
  }

  return {
    start: () => void start().catch(fail),
    receive: (signal) => void link.receive(signal).catch(fail),
    close: () => link.close(),
  };
}
