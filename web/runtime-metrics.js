let installed = false;
let gpuBufferBytes = 0;
let workersCreated = 0;
let workersTerminated = 0;
const trackedBuffers = new WeakSet();
const destroyedBuffers = new WeakSet();

function formatMemory(bytes) {
  if (!Number.isFinite(bytes)) return 'n/d';
  return bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : `${(bytes / 1024 ** 2).toFixed(0)} MB`;
}

function update() {
  const vram = document.querySelectorAll('[data-vram-value]');
  const worker = document.querySelectorAll('[data-workers-value]');
  for (const element of vram) element.textContent = `VRAM* ~${formatMemory(gpuBufferBytes)}`;
  for (const element of worker) {
    const active = Math.max(0, workersCreated - workersTerminated);
    const total = navigator.hardwareConcurrency;
    element.textContent = `Worker ${active}${Number.isFinite(total) ? `/${total}` : ''}`;
  }
  const title = `VRAM stimata dai buffer GPU creati dall’app (non include texture o memoria riservata dal driver): ${formatMemory(gpuBufferBytes)}. Worker rilevati: ${workersCreated} creati, ${workersTerminated} terminati; il browser non espone tutti i worker attivi.`;
  for (const element of [...vram, ...worker]) element.title = title;
}

function trackDevice(device) {
  if (!device || device.__appMetricsInstrumented) return;
  try { Object.defineProperty(device, '__appMetricsInstrumented', { value: true }); } catch { return; }
  const createBuffer = device.createBuffer.bind(device);
  try { device.createBuffer = (descriptor) => {
    const buffer = createBuffer(descriptor);
    if (!trackedBuffers.has(buffer)) {
      trackedBuffers.add(buffer);
      gpuBufferBytes += Number(descriptor?.size) || 0;
      update();
      const destroy = buffer.destroy.bind(buffer);
      try { buffer.destroy = () => {
        if (!destroyedBuffers.has(buffer)) {
          destroyedBuffers.add(buffer);
          gpuBufferBytes = Math.max(0, gpuBufferBytes - (Number(descriptor?.size) || 0));
          update();
        }
        return destroy();
      }; } catch { /* Il buffer resta conteggiato come allocazione osservata. */ }
    }
    return buffer;
  }; } catch { return; }
  device.lost?.then(() => update());
}

export function installRuntimeMetrics() {
  if (installed) return;
  installed = true;
  const Adapter = globalThis.GPUAdapter;
  if (Adapter?.prototype?.requestDevice) {
    const original = Adapter.prototype.requestDevice;
    try {
      Adapter.prototype.requestDevice = async function (...args) {
        const device = await original.apply(this, args);
        trackDevice(device);
        return device;
      };
    } catch (error) { console.debug('[runtime-metrics] impossibile tracciare requestDevice', error); }
  }
  if (globalThis.Worker && !globalThis.Worker.__appMetricsWrapped) {
    const OriginalWorker = globalThis.Worker;
    class ObservedWorker extends OriginalWorker {
      constructor(...args) {
        super(...args);
        workersCreated += 1;
        update();
        const terminate = this.terminate.bind(this);
        let terminated = false;
        this.terminate = () => {
          if (!terminated) {
            terminated = true;
            workersTerminated += 1;
            update();
          }
          return terminate();
        };
      }
    }
    Object.defineProperty(ObservedWorker, '__appMetricsWrapped', { value: true });
    try { globalThis.Worker = ObservedWorker; } catch (error) { console.debug('[runtime-metrics] impossibile tracciare Worker', error); }
  }
  globalThis.addEventListener('webgpuuncapturederror', (event) => console.error('[runtime-metrics] WebGPU', event.error));
  update();
  setInterval(update, 2000);
}
