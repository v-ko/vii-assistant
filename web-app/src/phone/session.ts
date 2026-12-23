import { acceptPairingConfirmation, type PairingOffer, pairingRequest } from "sivkit/peers/pairing";
import type { LinkStatus, Signal } from "sivkit/peers/peerLink";
import type { TrustedDevice, TrustStore } from "sivkit/peers/trust";
import {
  type Account,
  type Envelope,
  type PeerRejection,
  type RejectionReason,
  type SignalingStatus,
  XmppSignaling,
} from "sivkit/peers/xmppSignaling";
import {
  AGENT_SYNC_CHANNEL,
  BLOBS_CHANNEL,
  chatChannelLabel,
  createDataLink,
  type DataLink,
  parseChatChannelLabel,
  RPC_CHANNEL,
} from "../shared/call";
import { loadIdentity } from "../shared/identity";

// What the phone keeps after pairing: the account from the QR code and the paired desktop.
export type Pairing = { account: Account; desktop: TrustedDevice };

export const loadPairing = (): Pairing | null => JSON.parse(localStorage.getItem("pairing") ?? "null");
export const forgetPairing = () => localStorage.removeItem("pairing");

// Android WebViews name the phone model in the user agent, for example "Pixel 7 Build/...".
const deviceName = () =>
  /Android [^;]*; ([^;)]+)/.exec(navigator.userAgent)?.[1]?.replace(/ Build\/.*/, "") ?? "Phone";

type Log = (line: string) => void;

export type PhoneSessionCallbacks = {
  log: Log;
  onDataChannel: (channel: RTCDataChannel) => void;
  onSignalingStatus?: (status: SignalingStatus) => void;
  onLinkStatus?: (status: LinkStatus) => void;
  onRejected?: (message: string, reason: RejectionReason) => void;
  onRejectionCleared?: () => void;
};

export type PhoneSessionHandle = {
  stop: () => void;
  probe: (reason?: "resume" | "network") => void;
  openChatChannel: (sessionId: string) => void;
  closeChatChannel: (sessionId: string) => void;
  reopenAgentSyncChannel: () => void;
  reopenRpcChannel: () => void;
  reopenBlobsChannel: () => void;
  enableMicrophone: () => Promise<MediaStream>;
  getMicrophoneStream: () => MediaStream | null;
  muteMicrophone: () => void;
  releaseMicrophone: () => void;
};

// Starts the phone side and returns a handle that also works before async connect() completes.
export function startPhone(
  pairingText: string,
  callbacks: PhoneSessionCallbacks,
): PhoneSessionHandle {
  let stopFn = () => {};
  let probeFn: (reason?: "resume" | "network") => void = () => {};
  let link: DataLink | null = null;
  let pendingChatId: string | null = null;
  let micStream: MediaStream | null = null;
  let micPromise: Promise<MediaStream> | null = null;
  let micEpoch = 0;
  let stopped = false;

  const liveAudioTrack = (): MediaStreamTrack | null => {
    const track = micStream?.getAudioTracks()[0] ?? null;
    return track && track.readyState === "live" ? track : null;
  };

  const acquireMicrophone = async (): Promise<MediaStreamTrack> => {
    const existing = liveAudioTrack();
    if (existing) return existing;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone capture is not available in this browser");
    }
    const epoch = micEpoch;
    // Disable AEC so Android WebView records in normal audio mode instead of MODE_IN_COMMUNICATION,
    // which otherwise pulls Bluetooth A2DP music onto phone/speaker or drops it to mono HFP.
    micPromise ??= navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    let stream: MediaStream;
    try {
      stream = await micPromise;
    } finally {
      micPromise = null;
    }
    if (stopped || epoch !== micEpoch) {
      stream.getTracks().forEach((t) => t.stop());
      throw new Error("Microphone request cancelled");
    }
    micStream = stream;
    const track = stream.getAudioTracks()[0];
    if (!track) {
      stream.getTracks().forEach((t) => t.stop());
      micStream = null;
      throw new Error("No audio track returned by microphone");
    }
    return track;
  };

  const releaseMicrophone = () => {
    micEpoch++;
    micPromise = null;
    const stream = micStream;
    micStream = null;
    void link?.setAudioTrack(null);
    stream?.getTracks().forEach((t) => t.stop());
  };

  connect(pairingText, callbacks).then(
    (connected) => {
      if (stopped) {
        connected.stop();
        return;
      }
      stopFn = connected.stop;
      probeFn = connected.probe;
      link = connected.link;
      const track = liveAudioTrack();
      if (track) void link.setAudioTrack(track);
      if (pendingChatId) {
        link.openDataChannel(chatChannelLabel(pendingChatId));
      }
    },
    (error) => callbacks.log(`error: ${error}`),
  );

  return {
    stop: () => {
      stopped = true;
      pendingChatId = null;
      releaseMicrophone();
      link = null;
      probeFn = () => {};
      stopFn();
    },
    probe: (reason = "resume") => {
      if (stopped) return;
      probeFn(reason);
    },
    openChatChannel: (sessionId: string) => {
      if (stopped) return;
      pendingChatId = sessionId;
      link?.openDataChannel(chatChannelLabel(sessionId));
    },
    closeChatChannel: (sessionId: string) => {
      if (pendingChatId === sessionId) pendingChatId = null;
      link?.closeDataChannel(chatChannelLabel(sessionId));
    },
    reopenAgentSyncChannel: () => {
      if (stopped) return;
      link?.openDataChannel(AGENT_SYNC_CHANNEL);
    },
    reopenRpcChannel: () => {
      if (stopped) return;
      link?.openDataChannel(RPC_CHANNEL);
    },
    reopenBlobsChannel: () => {
      if (stopped) return;
      link?.openDataChannel(BLOBS_CHANNEL);
    },
    enableMicrophone: async () => {
      if (stopped) throw new Error("Phone session stopped");
      const track = await acquireMicrophone();
      track.enabled = true;
      if (link) {
        try {
          await link.setAudioTrack(track);
        } catch {
          // Local recording can proceed offline even if WebRTC peer link is currently down.
        }
      }
      if (!micStream) {
        throw new Error("Microphone stream unavailable");
      }
      return micStream;
    },
    getMicrophoneStream: () => (liveAudioTrack() ? micStream : null),
    muteMicrophone: () => {
      const track = liveAudioTrack();
      if (track) track.enabled = false;
    },
    releaseMicrophone,
  };
}

async function connect(
  pairingText: string,
  callbacks: PhoneSessionCallbacks,
): Promise<{ stop: () => void; probe: (reason?: "resume" | "network") => void; link: DataLink }> {
  const { log } = callbacks;
  const identity = await loadIdentity();
  const offer = pairingText.trim() ? (JSON.parse(pairingText) as PairingOffer) : null;
  // A new pairing replaces the paired desktop.
  if (offer) forgetPairing();
  const account: Account | undefined = offer
    ? { service: offer.service, account: offer.account, password: offer.password }
    : loadPairing()?.account;
  if (!account) throw new Error("scan the pairing QR code from vii");
  const fail = (error: unknown) => log(`error: ${error}`);
  let forceNextRedial = false;

  // The phone keeps one paired desktop in the page storage. Only a new pairing adds it, so a late
  // message does not bring back a forgotten desktop.
  const trust: TrustStore = {
    get: async (key) => {
      const desktop = loadPairing()?.desktop;
      return desktop?.publicKey === key ? desktop : undefined;
    },
    save: async (desktop) => {
      if (offer || loadPairing()?.desktop.publicKey === desktop.publicKey) {
        localStorage.setItem("pairing", JSON.stringify({ account, desktop } satisfies Pairing));
      }
    },
  };

  async function onUnknownSender(envelope: Envelope) {
    const desktop = offer && (await acceptPairingConfirmation(identity, trust, offer, envelope));
    if (!desktop) return log("ignored a message from an unknown key");
    log(`paired with ${desktop.name}`);
    link.start();
  }

  function formatDesktopRejection(rejection: PeerRejection): string {
    const desktop = loadPairing()?.desktop;
    if (rejection.reason === "decrypt_failed") {
      if (desktop && rejection.senderKey !== desktop.publicKey) {
        return "Desktop rejected connection: desktop pairing key changed. Re-pair in Settings or restore the desktop profile.";
      }
      return "Desktop rejected connection: pairing key mismatch (could not decrypt signaling message). Re-pair in Settings.";
    }
    if (rejection.reason === "unknown_sender") {
      return "Desktop rejected connection: this phone is not paired on the desktop. Re-pair in Settings.";
    }
    if (rejection.reason === "clock_skew") {
      const skewSuffix =
        rejection.skewMs !== undefined
          ? ` (${Math.round(Math.abs(rejection.skewMs) / 1000)}s off)`
          : "";
      return `Desktop rejected connection: device clocks are out of sync${skewSuffix}. Check date & time on both devices.`;
    }
    return "Desktop rejected connection: malformed signaling message.";
  }

  function onDesktopOnline() {
    if (loadPairing()) {
      callbacks.onRejectionCleared?.();
      const force = forceNextRedial;
      forceNextRedial = false;
      return link.start(force);
    }
    if (!offer) return;
    pairingRequest(identity, offer, deviceName()).then((request) => {
      xmpp.sendEnvelope(request);
      log("sent pairing request");
    }, fail);
  }

  const link = createDataLink({
    send: (signal) => {
      const desktop = loadPairing()?.desktop;
      if (desktop) xmpp.send(desktop.publicKey, signal).catch(fail);
    },
    log,
    sendAudio: true,
    getIceServers: () => xmpp.discoverIceServers(),
    onStatus: (status) => {
      if (status === "connected") callbacks.onRejectionCleared?.();
      callbacks.onLinkStatus?.(status);
    },
    onDataChannel: (channel) => {
      if (
        channel.label === AGENT_SYNC_CHANNEL ||
        channel.label === RPC_CHANNEL ||
        channel.label === BLOBS_CHANNEL ||
        parseChatChannelLabel(channel.label) !== null
      ) {
        callbacks.onDataChannel(channel);
      }
    },
  });
  const xmpp = new XmppSignaling(account, "phone", "desktop", identity, trust, {
    log,
    onStatus: callbacks.onSignalingStatus,
    onPeerOnline: onDesktopOnline,
    onMessage: (_desktop, message) => {
      const signal = message as Signal;
      if (signal.type === "answer") {
        callbacks.onRejectionCleared?.();
        link.receive(signal);
      }
    },
    onRejected: (rejection) => {
      const detail = formatDesktopRejection(rejection);
      log(detail);
      callbacks.onRejected?.(detail, rejection.reason);
      // Stop spinning 15s offer timeouts until desktop restarts, user retries, or app resumes.
      if (!link.connected()) link.close();
    },
    onUnknownSender,
  });

  return {
    link,
    probe: (reason = "resume") => {
      log(`connection probe (${reason})`);
      if (reason === "network") {
        forceNextRedial = true;
      }
      xmpp.probe();
      if (xmpp.online && loadPairing() && !link.connected()) {
        callbacks.onRejectionCleared?.();
        forceNextRedial = false;
        link.start();
      }
    },
    stop: () => {
      link.close();
      xmpp.disconnect();
    },
  };
}
