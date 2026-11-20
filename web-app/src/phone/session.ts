import { DeviceIdentity } from "sivkit/peers/identity";
import {
  acceptPairingConfirmation,
  acceptPairingRequest,
  type PairingConfirmation,
  PairingCode,
  type PairingOffer,
  pairingRequest,
} from "sivkit/peers/pairing";
import type { Signal } from "sivkit/peers/peerLink";
import type { TrustedDevice, TrustStore } from "sivkit/peers/trust";
import { type Account, type Envelope, XmppSignaling } from "sivkit/peers/xmppSignaling";
import { createCall, type Side } from "../shared/call";

// What the phone keeps after pairing: the account from the QR code and the paired desktop.
export type Pairing = { account: Account; desktop: TrustedDevice };

const loadIdentity = () => DeviceIdentity.load("vii-phone setup messages");

export const loadPairing = (): Pairing | null => JSON.parse(localStorage.getItem("pairing") ?? "null");
export const forgetPairing = () => localStorage.removeItem("pairing");

// Android WebViews name the phone model in the user agent, for example "Pixel 7 Build/...".
const deviceName = () =>
  /Android [^;]*; ([^;)]+)/.exec(navigator.userAgent)?.[1]?.replace(/ Build\/.*/, "") ?? "Phone";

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

export function startSide(side: Side, pairingText: string, log: Log): () => void {
  let stop = () => {};
  let stopped = false;
  const start = side === "desktop" ? startDesktop(log) : startPhone(pairingText, log);
  start.then(
    (stopSide) => (stopped ? stopSide() : (stop = stopSide)),
    (error) => log(`error: ${error}`),
  );
  return () => {
    stopped = true;
    stop();
  };
}

async function startDesktop(log: Log): Promise<() => void> {
  const config = window.VII_PHONE_CONFIG;
  if (!config) throw new Error("no vii config: only vii can open the desktop side");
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

  async function onUnknownSender(envelope: Envelope) {
    const device = code && (await acceptPairingRequest(identity, trust, envelope, code));
    if (!device) return log("ignored a message from an unknown key");
    await xmpp.send(device.publicKey, { type: "paired" } satisfies PairingConfirmation);
    log(`paired with ${device.name}`);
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
  let expiry: ReturnType<typeof setTimeout> | undefined;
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
    expiry = setTimeout(() => {
      log("the pairing code expired");
      postToVii("pairing_expired", {}).catch(fail);
    }, code.expiresAt - Date.now());
    log("waiting for the phone to pair");
  }

  async function onOnline() {
    if (newPassword) await changePassword(newPassword);
    if (pairing && !code) await showOffer();
  }

  const call = createCall((signal) => {
    if (phone) xmpp.send(phone.publicKey, signal).catch(fail);
  }, log);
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
      if (signal.type === "offer") call.receive(signal);
      // The phone asks again when the confirmation got lost.
      if (signal.type === "pair") await xmpp.send(device.publicKey, { type: "paired" } satisfies PairingConfirmation);
    },
    onUnknownSender,
  });

  return () => {
    clearTimeout(expiry);
    call.close();
    xmpp.disconnect();
  };
}

async function startPhone(pairingText: string, log: Log): Promise<() => void> {
  const identity = await loadIdentity();
  const offer = pairingText.trim() ? (JSON.parse(pairingText) as PairingOffer) : null;
  // A new pairing replaces the paired desktop.
  if (offer) forgetPairing();
  const account: Account | undefined = offer
    ? { service: offer.service, account: offer.account, password: offer.password }
    : loadPairing()?.account;
  if (!account) throw new Error("scan the pairing QR code from vii");
  const fail = (error: unknown) => log(`error: ${error}`);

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
    call.start();
  }

  function onDesktopOnline() {
    if (loadPairing()) return call.start();
    if (!offer) return;
    pairingRequest(identity, offer, deviceName()).then((request) => {
      xmpp.sendEnvelope(request);
      log("sent pairing request");
    }, fail);
  }

  const call = createCall((signal) => {
    const desktop = loadPairing()?.desktop;
    if (desktop) xmpp.send(desktop.publicKey, signal).catch(fail);
  }, log);
  const xmpp = new XmppSignaling(account, "phone", "desktop", identity, trust, {
    log,
    onPeerOnline: onDesktopOnline,
    onMessage: (_desktop, message) => {
      const signal = message as Signal;
      if (signal.type === "answer") call.receive(signal);
    },
    onUnknownSender,
  });

  return () => {
    call.close();
    xmpp.disconnect();
  };
}
