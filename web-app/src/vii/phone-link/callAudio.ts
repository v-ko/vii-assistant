// Resamples the phone's WebRTC audio track to 16 kHz mono Int16 PCM via AudioWorklet and
// streams 40 ms frames over localhost `/ws/call-audio` (authenticated via `vii-token`).
import { WS_AUTH_SUBPROTOCOL } from "../../shared/rpcClient";

type Log = (line: string) => void;

const SAMPLE_RATE = 16000;
// 40 ms of 16 kHz mono audio = 640 Int16 samples = 1280 bytes per WS frame.
const BATCH_SAMPLES = SAMPLE_RATE / 25;
const RETRY_WAIT_MS = 1000;
const MAX_BUFFERED_BYTES = 65536;

const senderProcessorCode = `
class PcmSender extends AudioWorkletProcessor {
  constructor() {
    super();
    this.batch = new Int16Array(${BATCH_SAMPLES});
    this.length = 0;
  }
  process(inputs) {
    const samples = inputs[0]?.[0];
    if (!samples) return true;
    for (let i = 0; i < samples.length; i++) {
      const clamped = Math.max(-1, Math.min(1, samples[i]));
      this.batch[this.length++] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      if (this.length === this.batch.length) {
        this.port.postMessage(this.batch.buffer, [this.batch.buffer]);
        this.batch = new Int16Array(${BATCH_SAMPLES});
        this.length = 0;
      }
    }
    return true;
  }
}
registerProcessor("pcm-sender", PcmSender);
`;

async function addWorkletModule(context: AudioContext, code: string): Promise<void> {
  const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
  try {
    await context.audioWorklet.addModule(url);
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function sendCallAudio(
  track: MediaStreamTrack,
  apiToken: string,
  log: Log,
): () => void {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${protocol}//${location.host}/ws/call-audio`;
  const context = new AudioContext({ sampleRate: SAMPLE_RATE });
  let socket: WebSocket | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | undefined;
  let stopped = false;

  const connect = () => {
    if (stopped) return;
    const ws = new WebSocket(url, [WS_AUTH_SUBPROTOCOL, apiToken]);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      if (stopped || socket !== ws) return;
      log("call-audio socket connected");
    };
    ws.onclose = (event) => {
      if (stopped || socket !== ws) return;
      socket = null;
      log(`call-audio socket closed (${event.code}), retrying`);
      retryTimer = setTimeout(connect, RETRY_WAIT_MS);
    };
    socket = ws;
  };

  const stop = () => {
    if (stopped) return;
    stopped = true;
    clearTimeout(retryTimer);
    track.removeEventListener("ended", stop);
    if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
      socket.close();
    }
    socket = null;
    void context.close();
  };

  const start = async () => {
    await addWorkletModule(context, senderProcessorCode);
    if (stopped) return;
    const sender = new AudioWorkletNode(context, "pcm-sender", { numberOfOutputs: 0 });
    sender.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
      if (
        socket?.readyState === WebSocket.OPEN &&
        socket.bufferedAmount < MAX_BUFFERED_BYTES
      ) {
        socket.send(event.data);
      }
    };
    context.createMediaStreamSource(new MediaStream([track])).connect(sender);
    await context.resume();
    if (stopped) return;
    // Open /ws/call-audio only once capture + resampling is actually running.
    connect();
    log("streaming phone audio to vii");
  };

  start().catch((error) => {
    log(`call-audio error: ${error}`);
    stop();
  });
  track.addEventListener("ended", stop);
  return stop;
}
