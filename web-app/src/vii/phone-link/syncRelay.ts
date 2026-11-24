// Relays messages between a WebRTC RTCDataChannel and vii's local /ws/agent-sync endpoint.

type Log = (line: string) => void;

const SESSION_ACTIVE_CLOSE_CODE = 4409;
const MAX_BUSY_RETRIES = 10;
const BUSY_RETRY_MS = 100;
const WS_AUTH_SUBPROTOCOL = "vii-token";

export function relayDataChannel(
  channel: RTCDataChannel,
  apiToken: string,
  log: Log,
): () => void {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${protocol}//${location.host}/ws/agent-sync`;
  const queued: string[] = [];
  let ws: WebSocket | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | undefined;
  let retries = 0;
  let closed = false;

  const stop = () => {
    if (closed) return;
    closed = true;
    clearTimeout(retryTimer);
    queued.length = 0;
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close();
    }
    ws = null;
    if (channel.readyState === "open" || channel.readyState === "connecting") {
      channel.close();
    }
  };

  const openWs = () => {
    if (closed || channel.readyState !== "open") return;
    const socket = new WebSocket(url, [WS_AUTH_SUBPROTOCOL, apiToken]);
    ws = socket;

    socket.onopen = () => {
      if (closed || ws !== socket) return;
      retries = 0;
      log("agent-sync relay connected");
      for (const msg of queued) socket.send(msg);
      queued.length = 0;
    };

    socket.onmessage = (event) => {
      if (closed || ws !== socket) return;
      if (channel.readyState === "open") {
        channel.send(typeof event.data === "string" ? event.data : String(event.data));
      }
    };

    socket.onerror = () => {
      if (closed || ws !== socket) return;
      log("agent-sync relay error");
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
      log(`agent-sync relay closed (${event.code})`);
      stop();
    };
  };

  channel.onmessage = (event) => {
    const data = typeof event.data === "string" ? event.data : String(event.data);
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(data);
    } else {
      queued.push(data);
    }
  };

  channel.onerror = () => {
    log("agent-sync channel error");
    stop();
  };

  channel.onclose = () => {
    stop();
  };

  // Wait until the data channel is open before opening /ws/agent-sync so full_state is not dropped.
  if (channel.readyState === "open") {
    openWs();
  } else {
    channel.onopen = () => openWs();
  }

  return stop;
}
