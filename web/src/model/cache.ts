const CACHE_NAME = "transformer-smasher-models-v2";
const MODEL_FILES = ["model.onnx", "model.onnx.data"] as const;

export type ModelBytes = {
  onnx: Uint8Array;
  data: Uint8Array;
};

export type DownloadProgress = {
  loaded: number;
  total: number;
};

export function modelFileUrls(onnxDir: string): { onnx: string; data: string } {
  return {
    onnx: `${onnxDir}/model.onnx`,
    data: `${onnxDir}/model.onnx.data`,
  };
}

export function downloadLabel(loaded: number, total: number): string {
  const loadedMb = Math.round(loaded / 1_000_000);
  if (total <= 0) {
    return `Downloading model ${loadedMb} MB`;
  }
  const totalMb = Math.round(total / 1_000_000);
  const percent = Math.round((loaded / total) * 100);
  return `Downloading model ${loadedMb} / ${totalMb} MB · ${percent}%`;
}

export function shouldCache(status: number): boolean {
  return status === 200;
}

export async function loadModelBytes(
  onnxDir: string,
  onProgress: (progress: DownloadProgress) => void,
  signal?: AbortSignal,
): Promise<ModelBytes> {
  const urls = modelFileUrls(onnxDir);
  const cache = await caches.open(CACHE_NAME);
  const onnx = await loadFile(cache, urls.onnx, onProgress, { loaded: 0, total: 0 }, signal);
  const data = await loadFile(
    cache,
    urls.data,
    onProgress,
    { loaded: onnx.bytes.byteLength, total: onnx.bytes.byteLength },
    signal,
  );
  return { onnx: onnx.bytes, data: data.bytes };
}

export async function cacheHasModel(onnxDir: string): Promise<boolean> {
  const cache = await caches.open(CACHE_NAME);
  const urls = modelFileUrls(onnxDir);
  return Boolean(await cache.match(urls.onnx) && await cache.match(urls.data));
}

export async function cacheIsEmpty(): Promise<boolean> {
  const cache = await caches.open(CACHE_NAME);
  return (await cache.keys()).length === 0;
}

export async function clearModelCache(): Promise<void> {
  await caches.delete(CACHE_NAME);
}

async function loadFile(
  cache: Cache,
  url: string,
  onProgress: (progress: DownloadProgress) => void,
  already: DownloadProgress,
  signal?: AbortSignal,
): Promise<{ bytes: Uint8Array }> {
  const cached = await cache.match(url);
  if (cached) {
    const bytes = new Uint8Array(await cached.arrayBuffer());
    onProgress({
      loaded: already.loaded + bytes.byteLength,
      total: already.total + bytes.byteLength,
    });
    return { bytes };
  }

  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(`Could not load ${fileName(url)}`);
  }
  const fileTotal = contentLength(response);
  const bytes = await readBytes(response, (loaded) => {
    onProgress({
      loaded: already.loaded + loaded,
      total: fileTotal > 0 ? already.total + fileTotal : 0,
    });
  }, signal);
  throwIfAborted(signal);
  if (shouldCache(response.status)) {
    await storeCachedFile(cache, url, bytes);
  }
  return { bytes };
}

export async function storeCachedFile(
  cache: Cache,
  url: string,
  bytes: Uint8Array,
): Promise<boolean> {
  try {
    await cache.put(url, new Response(bytesAsArrayBuffer(bytes), {
      headers: {
        "Content-Type": "application/octet-stream",
        "Content-Length": String(bytes.byteLength),
      },
    }));
    return true;
  } catch {
    return false;
  }
}

async function readBytes(
  response: Response,
  onChunk: (loaded: number) => void,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  if (!response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    onChunk(bytes.byteLength);
    return bytes;
  }

  const total = contentLength(response);
  const reader = response.body.getReader();
  const abort = () => {
    void reader.cancel();
  };
  signal?.addEventListener("abort", abort);
  try {
    if (total > 0) {
      return await readKnownSize(reader, total, onChunk);
    }
    return await readUnknownSize(reader, onChunk);
  } finally {
    signal?.removeEventListener("abort", abort);
  }
}

async function readKnownSize(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  total: number,
  onChunk: (loaded: number) => void,
): Promise<Uint8Array> {
  const bytes = new Uint8Array(total);
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    bytes.set(value, loaded);
    loaded += value.byteLength;
    onChunk(loaded);
  }
  return loaded === total ? bytes : bytes.subarray(0, loaded);
}

async function readUnknownSize(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  onChunk: (loaded: number) => void,
): Promise<Uint8Array> {
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    chunks.push(value);
    loaded += value.byteLength;
    onChunk(loaded);
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

function contentLength(response: Response): number {
  const raw = response.headers.get("Content-Length");
  if (!raw) {
    return 0;
  }
  const value = Number(raw);
  return Number.isFinite(value) && value > 0 ? value : 0;
}

function fileName(url: string): string {
  return MODEL_FILES.find((name) => url.endsWith(name)) ?? url;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException("The run was stopped.", "AbortError");
  }
}

function bytesAsArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  // Response and Cache.put want ArrayBuffer. TypeScript rejects Uint8Array here.
  if (bytes.buffer instanceof ArrayBuffer && bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength) {
    return bytes.buffer;
  }
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}
