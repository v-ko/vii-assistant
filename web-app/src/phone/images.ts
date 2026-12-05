// Client-side image compression and clipboard reading for phone chat attachments.

export interface PreparedImage {
  blob: Blob;
  name: string;
  mime: string;
  width: number | null;
  height: number | null;
}

const MAX_DIMENSION = 1600;
const JPEG_QUALITY = 0.82;

function loadImageElement(blob: Blob): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
  });
}

function canvasToBlob(canvas: HTMLCanvasElement, mime: string, quality: number): Promise<Blob | null> {
  return new Promise((resolve) => canvas.toBlob((b) => resolve(b), mime, quality));
}

export async function prepareImageForUpload(
  file: Blob,
  fallbackName = "image",
): Promise<PreparedImage> {
  const originalName =
    "name" in file && typeof (file as File).name === "string" && (file as File).name
      ? (file as File).name
      : fallbackName;
  const origMime = file.type || "image/jpeg";

  try {
    const img = await loadImageElement(file);
    const origW = img.naturalWidth || img.width;
    const origH = img.naturalHeight || img.height;
    if (!origW || !origH) {
      return { blob: file, name: originalName, mime: origMime, width: null, height: null };
    }

    const scale = Math.min(1, MAX_DIMENSION / Math.max(origW, origH));
    const width = Math.max(1, Math.round(origW * scale));
    const height = Math.max(1, Math.round(origH * scale));

    // Keep small already-compressed images as-is.
    if (scale === 1 && file.size <= 300 * 1024) {
      return { blob: file, name: originalName, mime: origMime, width, height };
    }

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return { blob: file, name: originalName, mime: origMime, width, height };
    }
    ctx.drawImage(img, 0, 0, width, height);

    const targetMime = origMime === "image/png" ? "image/webp" : "image/jpeg";
    const compressed =
      (await canvasToBlob(canvas, targetMime, JPEG_QUALITY)) ??
      (await canvasToBlob(canvas, "image/jpeg", JPEG_QUALITY));

    if (!compressed || (scale === 1 && compressed.size >= file.size)) {
      return { blob: file, name: originalName, mime: origMime, width, height };
    }
    const ext = compressed.type === "image/webp" ? "webp" : "jpg";
    const base = originalName.replace(/\.[^.]+$/, "") || "image";
    return {
      blob: compressed,
      name: `${base}.${ext}`,
      mime: compressed.type || "image/jpeg",
      width,
      height,
    };
  } catch {
    return { blob: file, name: originalName, mime: origMime, width: null, height: null };
  }
}

export async function readClipboardImage(): Promise<Blob | null> {
  if (!navigator.clipboard?.read) return null;
  const items = await navigator.clipboard.read();
  for (const item of items) {
    const imgType = item.types.find((t) => t.startsWith("image/"));
    if (imgType) {
      return await item.getType(imgType);
    }
  }
  return null;
}
