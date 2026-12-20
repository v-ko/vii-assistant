import {
  acceptPairingRequest,
  type PairingConfirmation,
  PairingCode,
  type PairingOffer,
} from "sivkit/peers/pairing";
import type { Signal } from "sivkit/peers/peerLink";
import type { TrustedDevice, TrustStore } from "sivkit/peers/trust";
import { type Account, type Envelope, XmppSignaling } from "sivkit/peers/xmppSignaling";
import {
  AGENT_SYNC_CHANNEL,
  BLOBS_CHANNEL,
  createDataLink,
  parseChatChannelLabel,
  RPC_CHANNEL,
} from "../../shared/call";
import { loadIdentity } from "../../shared/identity";
import { sendCallAudio } from "./callAudio";
import { relayDataChannel } from "./syncRelay";

declare global {
  // vii sets this before the page's code runs.
  interface Window {
    VII_PHONE_CONFIG?: Account & {
      name: string;
      phone: TrustedDevice | null;
      pairing: boolean;
      // Set after a phone was removed. vii keeps it until the page reports the change.
      newPassword: string | null;
      apiToken: string;
    };
  }
}

type Log = (line: string) => void;

// The desktop side of the call: it answers the paired phone and plays its audio.
export async function startLink(log: Log): Promise<void> {
  const config = window.VII_PHONE_CONFIG;
  if (!config) throw new Error("no vii config: only vii can open this page");
  const { apiToken, service, account, name, pairing } = config;
  const identity = await loadIdentity();
  let code: PairingCode | null = null;
  let phone = config.phone;
  let password = config.password;
  let newPassword = config.newPassword;
  const fail = (error: unknown) => log(`error: ${error}`);

  async function postToVii(path: string, body: object) {
    const response = await fetch(`/phone/${path}`, {
      method: "POST",
      headers: { Authorization: `Bearer ${apiToken}`, "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new Error(`vii answered ${response.status}`);
  }

  // vii keeps one paired phone in its config. A new pairing replaces it.
  const trust: TrustStore = {
    get: async (key) => (phone?.publicKey === key ? phone : undefined),
    save: async (device) => {
      phone = device;
      await postToVii("device", device);
    },
  };

  async function onUnknownSender(envelope: Envelope): Promise<boolean> {
    if (!code) {
      log("rejected a message from an unknown phone (not paired)");
      return false;
    }
    const device = await acceptPairingRequest(identity, trust, envelope, code);
    if (!device) {
      log("ignored a message from an unknown key");
      return true;
    }
    await xmpp.send(device.publicKey, { type: "paired" } satisfies PairingConfirmation);
    log(`paired with ${device.name}`);
    return true;
  }

  // After a removal, the removed phone still knows the password. The change is tried again at
  // each login until it works. After a lost report, the login with the old password fails.
  async function changePassword(pending: string) {
    if (password !== pending) await xmpp.changePassword(pending);
    password = pending;
    newPassword = null;
    log("changed the XMPP password");
    // A lost report is found at the next start, so it does not stop the pairing offer.
    await postToVii("password_changed", {}).catch(fail);
  }

  // The offer carries the password, so it waits for a pending change.
  async function showOffer() {
    code = new PairingCode();
    const offer: PairingOffer = {
      service,
      account,
      password,
      publicKey: identity.publicKey,
      name,
      code: code.text,
    };
    await postToVii("pairing_text", { text: JSON.stringify(offer) });
    setTimeout(() => {
      log("the pairing code expired");
      postToVii("pairing_expired", {}).catch(fail);
    }, code.expiresAt - Date.now());
    log("waiting for the phone to pair");
  }

  async function onOnline() {
    if (newPassword) await changePassword(newPassword);
    if (pairing && !code) await showOffer();
  }

  const relays = new Map<string, () => void>();
  const resolveRelayPath = (label: string): string | null => {
    if (label === AGENT_SYNC_CHANNEL) return "/ws/agent-sync";
    if (label === RPC_CHANNEL) return "/ws/agent-rpc";
    if (label === BLOBS_CHANNEL) return "/ws/blobs";
    const sessionId = parseChatChannelLabel(label);
    if (sessionId) return `/ws/chat-sync/${encodeURIComponent(sessionId)}?client=phone`;
    return null;
  };

  let stopAudio = () => {};
  const link = createDataLink({
    send: (signal) => {
      if (phone) xmpp.send(phone.publicKey, signal).catch(fail);
    },
    log,
    getIceServers: () => xmpp.discoverIceServers(),
    onTrack: (track) => {
      if (track.kind !== "audio") return;
      stopAudio();
      stopAudio = sendCallAudio(track, apiToken, log);
    },
    onDataChannel: (channel) => {
      const wsPath = resolveRelayPath(channel.label);
      if (!wsPath) return;
      relays.get(channel.label)?.();
      const stop = relayDataChannel(channel, wsPath, apiToken, log, () => {
        if (relays.get(channel.label) === stop) relays.delete(channel.label);
      });
      relays.set(channel.label, stop);
    },
  });
  const xmpp = new XmppSignaling(config, "desktop", "phone", identity, trust, {
    log,
    onStatus: (status) => {
      if (status === "online") onOnline().catch(fail);
    },
    onAuthFailed: () => {
      if (!newPassword || password === newPassword) return undefined;
      password = newPassword;
      return password;
    },
    onMessage: async (device, message) => {
      const signal = message as Signal | { type: "pair" };
      if (signal.type === "offer") link.receive(signal);
      // The phone asks again when the confirmation got lost.
      if (signal.type === "pair") await xmpp.send(device.publicKey, { type: "paired" } satisfies PairingConfirmation);
    },
    onUnknownSender,
  });
}
