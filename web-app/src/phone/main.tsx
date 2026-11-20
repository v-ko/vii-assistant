import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { canScanQrCodes, scanQrCode } from "./scan";
import { forgetPairing, loadPairing, startSide } from "./session";
import type { Side } from "../shared/call";

function sideFromUrl(): Side | null {
  const side = new URLSearchParams(location.search).get("side");
  return side === "phone" || side === "desktop" ? side : null;
}

function QrScanner({ onCode, onError }: {
  onCode: (text: string) => void;
  onError: (error: unknown) => void;
}) {
  const video = useRef<HTMLVideoElement>(null);
  useEffect(() => scanQrCode(video.current!, onCode, onError), []);
  return <video ref={video} muted playsInline style={{ width: "100%" }} />;
}

function PairedDesktop({ onForget }: { onForget: () => void }) {
  // The session updates the last-seen time, and each log line renders this again.
  const pairing = loadPairing();
  if (!pairing) return <p>No desktop is paired.</p>;
  const { name, pairedAt, lastSeen } = pairing.desktop;
  return (
    <p>
      Paired with {name} on {new Date(pairedAt).toLocaleString()}.
      {lastSeen && ` Last seen ${new Date(lastSeen).toLocaleString()}.`}{" "}
      <button onClick={onForget}>Forget</button>
    </p>
  );
}

function SideView({ side }: { side: Side }) {
  const [lines, setLines] = useState<string[]>([]);
  // vii allows sound without a click, and nobody clicks its hidden page.
  const [started, setStarted] = useState(window.VII_PHONE_CONFIG !== undefined);
  const [pairingText, setPairingText] = useState("");
  const [scanning, setScanning] = useState(false);

  useEffect(() => {
    if (!started) return;
    return startSide(side, pairingText, (line) => {
      // vii shows the console lines as the phone status.
      console.log(line);
      setLines((old) => [...old, line]);
    });
  }, [side, started]);

  return (
    <main>
      <h1>Vii phone: {side} side</h1>
      {side === "phone" && (
        <PairedDesktop
          onForget={() => {
            forgetPairing();
            setStarted(false);
            setPairingText("");
            setLines([]);
          }}
        />
      )}
      {!started && side === "phone" && (
        <textarea
          placeholder="To pair, paste the pairing text from vii"
          value={pairingText}
          onChange={(event) => setPairingText(event.target.value)}
        />
      )}
      {!started && side === "phone" && canScanQrCodes && !scanning && (
        <button onClick={() => setScanning(true)}>Scan a new pairing QR code</button>
      )}
      {scanning && (
        <QrScanner
          onCode={(text) => {
            setScanning(false);
            setPairingText(text);
            setStarted(true);
          }}
          onError={(error) => {
            setScanning(false);
            setLines((old) => [...old, `Camera error: ${error}`]);
          }}
        />
      )}
      {/* Browsers only make and play sound after the user clicks on the page. */}
      {!started && !scanning && <button onClick={() => setStarted(true)}>Start</button>}
      <pre>{lines.join("\n")}</pre>
    </main>
  );
}

function App() {
  const side = sideFromUrl();
  if (side === null) {
    return (
      <main>
        <h1>Vii phone</h1>
        <p>
          Open as <a href="?side=phone">phone</a> or <a href="?side=desktop">desktop</a>.
        </p>
      </main>
    );
  }
  return <SideView side={side} />;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
