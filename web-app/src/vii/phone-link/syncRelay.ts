// Relays messages between a named WebRTC RTCDataChannel and a local vii WebSocket endpoint.
import {
  createDataChannelTextDeframer,
  createDataChannelTextSender,
} from "sivkit/storage/sync/SyncTransport";

type Log = (line: string) => void;

const SESSION_ACTIVE_CLOSE_CODE = 4409;
const MAX_BUSY_RETRIES = 10;
const BUSY_RETRY_MS = 100;
const WS_AUTH_SUBPROTOCOL = "vii-token";

export function relayDataChannel(
  channel: RTCDataChannel,
  wsPath: string,
  apiToken: string,
  log: Log,
  onStopped?: () => void,
): () => void {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${protocol}//${location.host}${wsPath}`;
  const label = channel.label || wsPath;
  const queued: Array<string | ArrayBuffer> = [];
  let ws: WebSocket | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | undefined;
  let retries = 0;
  let closed = false;
  channel.binaryType = "arraybuffer";

  const textSender = createDataChannelTextSender(channel);
  const deliverToWs = (payload: string | ArrayBuffer) => {
    if (closed) return;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(payload);
    } else {
      queued.push(payload);
    }
  };
  const textDeframer = createDataChannelTextDeframer((msg) => deliverToWs(msg), {
    onError: (reason) => {
      log(`${label} relay framing error: ${reason}`);
      stop();
    },
  });

  const stop = () => {
    if (closed) return;
    closed = true;
    clearTimeout(retryTimer);
    queued.length = 0;
    textSender.dispose();
    textDeframer.clear();
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close();
    }
    ws = null;
    if (channel.readyState === "open" || channel.readyState === "connecting") {
      channel.close();
    }
    onStopped?.();
  };

  const openWs = () => {
    if (closed || channel.readyState !== "open") return;
    const socket = new WebSocket(url, [WS_AUTH_SUBPROTOCOL, apiToken]);
    socket.binaryType = "arraybuffer";
    ws = socket;

    socket.onopen = () => {
      if (closed || ws !== socket) return;
      retries = 0;
      log(`${label} relay connected`);
      for (const msg of queued) socket.send(msg);
      queued.length = 0;
    };

    socket.onmessage = (event) => {
      if (closed || ws !== socket) return;
      if (channel.readyState === "open") {
        try {
          if (typeof event.data === "string") {
            textSender.send(event.data);
          } else if (event.data instanceof ArrayBuffer) {
            channel.send(event.data);
          } else if (event.data instanceof Blob) {
            event.data.arrayBuffer().then((buf) => {
              if (!closed && channel.readyState === "open") {
                try {
                  channel.send(buf);
                } catch (err) {
                  log(`${label} relay send error: ${err instanceof Error ? err.message : String(err)}`);
                  stop();
                }
              }
            }, () => {});
          } else {
            textSender.send(String(event.data));
          }
        } catch (err) {
          log(`${label} relay send error: ${err instanceof Error ? err.message : String(err)}`);
          stop();
        }
      }
    };

    socket.onerror = () => {
      if (closed || ws !== socket) return;
      log(`${label} relay error`);
    };

    socket.onclose = (event) => {
      if (closed || ws !== socket) return;
      ws = null;
      // On reconnect the prior local socket may still be tearing down; retry briefly on 4409.
      if (event.code === SESSION_ACTIVE_CLOSE_CODE && retries < MAX_BUSY_RETRIES) {
        retries += 1;
        retryTimer = setTimeout(openWs, BUSY_RETRY_MS);
        return;
      }
      log(`${label} relay closed (${event.code})`);
      stop();
    };
  };

  channel.onmessage = (event) => {
    if (typeof event.data === "string") {
      textDeframer.push(event.data);
    } else if (event.data instanceof ArrayBuffer) {
      deliverToWs(event.data);
    } else if (event.data instanceof Blob) {
      event.data.arrayBuffer().then(deliverToWs, () => {});
    } else {
      textDeframer.push(String(event.data));
    }
  };

  channel.onerror = (event) => {
    const err = (event as Event & { error?: { message?: string; errorDetail?: string } }).error;
    const detail = err?.message || err?.errorDetail || "";
    log(detail ? `${label} channel error: ${detail}` : `${label} channel error`);
    stop();
  };

  channel.onclose = () => {
    stop();
  };

  // Wait until the data channel is open before opening the local WS so full_state is not dropped.
  if (channel.readyState === "open") {
    openWs();
  } else {
    channel.onopen = () => openWs();
  }

  return stop;
}
