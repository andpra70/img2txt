const DIRECTORY = 'img2txt-model-assets-v1';
const inFlightWrites = new Map();
let installed = false;
let cachedFetch = null;
let bytesRead = 0;
let bytesWritten = 0;

function log(event, details = {}) {
  console.info('[model-opfs]', event, { ...details, bytesRead, bytesWritten });
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return 'n/d';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(0)} MB`;
  return `${(bytes / 1024).toFixed(0)} KB`;
}

function isModelAsset(input, init) {
  if (init?.method && init.method.toUpperCase() !== 'GET') return false;
  const headers = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined));
  if (headers.has('range')) return false;
  try {
    const url = new URL(input instanceof Request ? input.url : input, location.href);
    return /(^|\.)huggingface\.co$|(^|\.)xethub\.hf\.co$/i.test(url.hostname)
      && (url.pathname.includes('/resolve/') || url.hostname !== 'huggingface.co');
  } catch {
    return false;
  }
}

async function digest(value) {
  const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value));
  return [...new Uint8Array(bytes)].map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

async function getDirectory() {
  if (!navigator.storage?.getDirectory) throw new Error('OPFS non disponibile in questo browser.');
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle(DIRECTORY, { create: true });
}

async function readEntry(directory, key) {
  try {
    const [fileHandle, metaHandle] = await Promise.all([
      directory.getFileHandle(key),
      directory.getFileHandle(`${key}.json`),
    ]);
    const [file, metadataFile] = await Promise.all([fileHandle.getFile(), metaHandle.getFile()]);
    const metadata = JSON.parse(await metadataFile.text());
    bytesRead += file.size;
    log('asset letto da OPFS', { url: metadata.url, size: formatBytes(file.size) });
    return new Response(file, { status: 200, headers: metadata.headers });
  } catch (error) {
    if (error?.name !== 'NotFoundError') log('lettura OPFS fallita', { message: error?.message });
    return null;
  }
}

async function writeEntry(directory, key, url, response) {
  if (!response.ok || response.status !== 200 || !response.body) return;
  if (inFlightWrites.has(key)) return inFlightWrites.get(key);
  const writing = (async () => {
    try {
      const fileHandle = await directory.getFileHandle(key, { create: true });
      const writable = await fileHandle.createWritable();
      await response.body.pipeTo(writable);
      const file = await fileHandle.getFile();
      const headers = {};
      for (const name of ['content-type', 'content-length', 'etag', 'last-modified', 'cache-control']) {
        const value = response.headers.get(name);
        if (value) headers[name] = value;
      }
      const metadataHandle = await directory.getFileHandle(`${key}.json`, { create: true });
      const metadataWriter = await metadataHandle.createWritable();
      await metadataWriter.write(JSON.stringify({ url, headers, savedAt: Date.now() }));
      await metadataWriter.close();
      bytesWritten += file.size;
      log('asset salvato in OPFS', { url, size: formatBytes(file.size) });
    } catch (error) {
      log('salvataggio OPFS fallito; userò la cache di rete', { url, name: error?.name, message: error?.message });
    } finally {
      inFlightWrites.delete(key);
    }
  })();
  inFlightWrites.set(key, writing);
  return writing;
}

export async function installModelOpfs() {
  if (installed) return globalThis.modelOpfs;
  if (!navigator.storage?.getDirectory) {
    log('OPFS non supportato');
    globalThis.modelOpfs = { supported: false, bytesRead: 0, bytesWritten: 0 };
    return globalThis.modelOpfs;
  }
  try {
    await getDirectory();
    const persistent = await navigator.storage.persist?.();
    const estimate = await navigator.storage.estimate?.();
    log('cache persistente inizializzata', {
      persistent: Boolean(persistent),
      quota: estimate?.quota ? formatBytes(estimate.quota) : 'n/d',
      usage: estimate?.usage ? formatBytes(estimate.usage) : 'n/d',
    });
    cachedFetch = globalThis.fetch.bind(globalThis);
    globalThis.fetch = async (input, init) => {
      if (!isModelAsset(input, init)) return cachedFetch(input, init);
      const url = input instanceof Request ? input.url : new URL(input, location.href).href;
      const requestKey = await digest(url);
      const directory = await getDirectory().catch(() => null);
      if (!directory) return cachedFetch(input, init);
      if (inFlightWrites.has(requestKey)) await inFlightWrites.get(requestKey);
      const cached = await readEntry(directory, requestKey);
      if (cached) return cached;
      const response = await cachedFetch(input, init);
      if (response.ok && response.status === 200) {
        const clone = response.clone();
        void writeEntry(directory, requestKey, url, clone);
      }
      return response;
    };
    installed = true;
    globalThis.modelOpfs = {
      supported: true,
      get bytesRead() { return bytesRead; },
      get bytesWritten() { return bytesWritten; },
      async estimate() { return navigator.storage.estimate(); },
    };
    return globalThis.modelOpfs;
  } catch (error) {
    log('OPFS inizializzazione fallita; resta attiva la cache browser standard', { name: error?.name, message: error?.message });
    globalThis.modelOpfs = { supported: false, bytesRead: 0, bytesWritten: 0 };
    return globalThis.modelOpfs;
  }
}
