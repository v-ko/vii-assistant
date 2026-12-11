// Lightweight WebSocket client for Vii's loopback `/ws/blobs` chunked transfer endpoint.
import { WS_AUTH_SUBPROTOCOL } from "../../shared/rpcClient";

const CHUNK_BYTES = 16 * 1024;

export interface UploadedBlob {
  hash: string;
  path: string;
}

export class WsBlobClient {
  private readonly url: string;
  private readonly token: string;
  private ws: WebSocket | null = null;
  private connectPromise: Promise<WebSocket> | null = null;
  private queue: Promise<unknown> = Promise.resolve();
  private seq = 0;
  private closed = false;

  constructor(url: string, token: string) {
    this.url = url;
    this.token = token;
  }

  close(): void {
    this.closed = true;
    this.connectPromise = null;
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      this.ws = null;
    }
  }

  uploadBlob(blob: Blob, name: string): Promise<UploadedBlob> {
    return this.enqueue(() => this.doUpload(blob, name));
  }

  fetchBlob(path: string): Promise<Blob> {
    return this.enqueue(() => this.doFetch(path));
  }

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.queue.then(fn, fn);
    this.queue = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  }

  private ensureSocket(): Promise<WebSocket> {
    if (this.closed) {
      return Promise.reject(new Error("Blob client closed"));
    }
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      return Promise.resolve(this.ws);
    }
    if (this.connectPromise) return this.connectPromise;

    this.connectPromise = new Promise<WebSocket>((resolve, reject) => {
      const ws = new WebSocket(this.url, [WS_AUTH_SUBPROTOCOL, this.token]);
      ws.binaryType = "arraybuffer";
      const onOpen = () => {
        cleanup();
        this.ws = ws;
        this.connectPromise = null;
        resolve(ws);
      };
      const onError = () => {
        cleanup();
        this.connectPromise = null;
        reject(new Error("Blob WebSocket connection failed"));
      };
      const onClose = () => {
        if (this.ws === ws) this.ws = null;
        this.connectPromise = null;
      };
      const cleanup = () => {
        ws.removeEventListener("open", onOpen);
        ws.removeEventListener("error", onError);
      };
      ws.addEventListener("open", onOpen);
      ws.addEventListener("error", onError);
      ws.addEventListener("close", onClose);
    });
    return this.connectPromise;
  }

  private async doUpload(blob: Blob, name: string): Promise<UploadedBlob> {
    const ws = await this.ensureSocket();
    const id = `up-${++this.seq}`;
    const buf = await blob.arrayBuffer();

    return await new Promise<UploadedBlob>((resolve, reject) => {
      const finish = (err: Error | null, res?: UploadedBlob) => {
        ws.removeEventListener("message", onMessage);
        ws.removeEventListener("close", onClose);
        if (err) reject(err);
        else resolve(res!);
      };
      const onClose = () => finish(new Error("Blob WebSocket closed during upload"));
      const onMessage = (event: MessageEvent) => {
        if (typeof event.data !== "string") return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(event.data);
        } catch {
          return;
        }
        if (msg.id !== id) return;
        if (msg.op === "ok") {
          finish(null, {
            hash: String(msg.hash ?? ""),
            path: String(msg.path ?? ""),
          });
        } else if (msg.op === "error") {
          finish(new Error(String(msg.message ?? "Blob upload failed")));
        }
      };

      ws.addEventListener("message", onMessage);
      ws.addEventListener("close", onClose);

      try {
        ws.send(
          JSON.stringify({
            op: "put",
            id,
            path: name,
            mime: blob.type || "application/octet-stream",
            size: buf.byteLength,
          }),
        );
        for (let offset = 0; offset < buf.byteLength; offset += CHUNK_BYTES) {
          ws.send(buf.slice(offset, offset + CHUNK_BYTES));
        }
        ws.send(JSON.stringify({ op: "end", id }));
      } catch (err) {
        finish(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  private async doFetch(path: string): Promise<Blob> {
    const ws = await this.ensureSocket();
    const id = `get-${++this.seq}`;

    return await new Promise<Blob>((resolve, reject) => {
      let mime = "application/octet-stream";
      const chunks: ArrayBuffer[] = [];

      const finish = (err: Error | null, res?: Blob) => {
        ws.removeEventListener("message", onMessage);
        ws.removeEventListener("close", onClose);
        if (err) reject(err);
        else resolve(res!);
      };
      const onClose = () => finish(new Error("Blob WebSocket closed during download"));
      const onMessage = (event: MessageEvent) => {
        if (event.data instanceof ArrayBuffer) {
          chunks.push(event.data);
          return;
        }
        if (typeof event.data !== "string") return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(event.data);
        } catch {
          return;
        }
        if (msg.id !== id) return;
        if (msg.op === "meta") {
          mime = String(msg.mime ?? mime);
        } else if (msg.op === "end") {
          finish(null, new Blob(chunks, { type: mime }));
        } else if (msg.op === "error") {
          finish(new Error(String(msg.message ?? "Blob download failed")));
        }
      };

      ws.addEventListener("message", onMessage);
      ws.addEventListener("close", onClose);

      try {
        ws.send(JSON.stringify({ op: "get", id, path }));
      } catch (err) {
        finish(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }
}
