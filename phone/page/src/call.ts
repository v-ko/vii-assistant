import { PeerLink, type Signal } from "sivkit/peers/peerLink";

export type Side = "phone" | "desktop";

export type Call = { start: () => void; receive: (signal: Signal) => void; close: () => void };

// The phone calls and sends its microphone; the desktop answers and plays it.
export function createCall(send: (signal: Signal) => void, log: (line: string) => void): Call {
  // Opened once and reused when the desktop comes online again.
  let microphone: Promise<MediaStream> | null = null;
  const player = new Audio();
  const fail = (error: unknown) => log(`error: ${error}`);
  const link = new PeerLink({
    send,
    log,
    onStatus: (status) => log(`call ${status}`),
    onTrack: (track) => {
      player.srcObject = new MediaStream([track]);
      player.play().catch(fail);
      log("receiving audio");
    },
  });

  async function start() {
    // XMPP can come back while the call still runs.
    if (link.connected) return;
    microphone ??= navigator.mediaDevices.getUserMedia({ audio: true });
    await link.call((await microphone).getAudioTracks());
  }

  return {
    start: () => void start().catch(fail),
    receive: (signal) => void link.receive(signal).catch(fail),
    close: () => {
      link.close();
      // A denied request was already logged by start.
      microphone?.then((stream) => stream.getTracks().forEach((track) => track.stop()), () => {});
      player.srcObject = null;
    },
  };
}
