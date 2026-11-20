import { acceptPairingConfirmation, type PairingOffer, pairingRequest } from "sivkit/peers/pairing";
import type { Signal } from "sivkit/peers/peerLink";
import type { TrustedDevice, TrustStore } from "sivkit/peers/trust";
import { type Account, type Envelope, XmppSignaling } from "sivkit/peers/xmppSignaling";
import { createCall } from "../shared/call";
import { loadIdentity } from "../shared/identity";

// What the phone keeps after pairing: the account from the QR code and the paired desktop.
export type Pairing = { account: Account; desktop: TrustedDevice };

export const loadPairing = (): Pairing | null => JSON.parse(localStorage.getItem("pairing") ?? "null");
export const forgetPairing = () => localStorage.removeItem("pairing");

// Android WebViews name the phone model in the user agent, for example "Pixel 7 Build/...".
const deviceName = () =>
  /Android [^;]*; ([^;)]+)/.exec(navigator.userAgent)?.[1]?.replace(/ Build\/.*/, "") ?? "Phone";

type Log = (line: string) => void;

// Starts the phone side and returns a stop function, which also works before the start completes.
export function startPhone(pairingText: string, log: Log): () => void {
  let stop = () => {};
  let stopped = false;
  connect(pairingText, log).then(
    (stopPhone) => (stopped ? stopPhone() : (stop = stopPhone)),
    (error) => log(`error: ${error}`),
  );
  return () => {
    stopped = true;
    stop();
  };
}

async function connect(pairingText: string, log: Log): Promise<() => void> {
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
