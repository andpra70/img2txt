const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const SWIN_MODEL = 'Xenova/swin2SR-lightweight-x2-64';
const TEXT_IMAGE_MODEL = 'onnx-community/Janus-Pro-1B-ONNX';
const MAX_FILE_SIZE = 20 * 1024 * 1024;
const transformersModulePromise = (async () => {
  const { installRuntimeMetrics } = await import('../runtime-metrics.js');
  installRuntimeMetrics();
  const { installModelOpfs } = await import('../model-opfs.js');
  await installModelOpfs();
  return import(TRANSFORMERS_URL);
})();

const elements = {
  operation: document.querySelector('#operation'),
  sourceControls: document.querySelector('#source-controls'),
  promptControls: document.querySelector('#prompt-controls'),
  sourceImage: document.querySelector('#source-image'),
  sourcePreviewWrap: document.querySelector('#source-preview-wrap'),
  sourcePreview: document.querySelector('#source-preview'),
  prompt: document.querySelector('#prompt'),
  runButton: document.querySelector('#run-button'),
  runLabel: document.querySelector('#run-label'),
  runtimeBadge: document.querySelector('#runtime-badge'),
  memoryLabel: document.querySelector('#memory-label'),
  resultTitle: document.querySelector('#result-title'),
  empty: document.querySelector('#result-empty'),
  loading: document.querySelector('#result-loading'),
  loadingTitle: document.querySelector('#loading-title'),
  loadingMessage: document.querySelector('#loading-message'),
  progressBar: document.querySelector('#progress-bar'),
  progressLabel: document.querySelector('#progress-label'),
  error: document.querySelector('#result-error'),
  errorMessage: document.querySelector('#error-message'),
  output: document.querySelector('#result-output'),
  canvas: document.querySelector('#result-canvas'),
  download: document.querySelector('#download-result'),
};

let selectedFile = null;
let previewUrl = null;
let swinPipelinePromise = null;
let textImageModelPromise = null;
let textImageProcessorPromise = null;
let resultUrl = null;
let busy = false;
const memoryState = { downloaded: new Map(), runtimeBytes: 0 };

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return 'n/d';
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

function updateMemoryBadge() {
  const weights = [...memoryState.downloaded.values()].reduce((sum, size) => sum + size, 0);
  const jsHeap = performance.memory?.usedJSHeapSize;
  elements.memoryLabel.textContent = `Pesi ${formatBytes(weights)} · runtime ${formatBytes(jsHeap ?? memoryState.runtimeBytes)}`;
  elements.memoryBadge?.setAttribute('title', `Pesi scaricati (stima): ${formatBytes(weights)}. Heap JavaScript: ${formatBytes(jsHeap ?? memoryState.runtimeBytes)}. La VRAM effettiva non è esposta da WebGPU.`);
}

function logEvent(level, event, details = {}) {
  const log = console[level] ?? console.log;
  log.call(console, `[img2img] ${event}`, { timestamp: new Date().toISOString(), ...details });
}

function summarizeError(error) {
  const cause = error?.cause;
  return {
    name: error?.name ?? typeof error,
    message: error?.message ?? String(error),
    stack: error?.stack,
    cause: cause ? { name: cause.name, message: cause.message, stack: cause.stack } : undefined,
  };
}

function instrumentWebGPU() {
  if (!navigator.gpu) return;
  navigator.gpu.requestAdapter().then((adapter) => {
    if (!adapter) return logEvent('warn', 'WebGPU adapter non disponibile');
    logEvent('info', 'WebGPU adapter', { info: adapter.info ?? 'non esposto', features: [...adapter.features], limits: { maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize } });
    return adapter.requestDevice().then((device) => {
      device.addEventListener('uncapturederror', (event) => logEvent('error', 'WebGPU uncaptured error', { error: summarizeError(event.error), model: currentModelName() }));
      device.lost.then((info) => logEvent('error', 'WebGPU device lost', { reason: info.reason, message: info.message, model: currentModelName() }));
      device.destroy();
    });
  }).catch((error) => logEvent('warn', 'Impossibile leggere informazioni adapter WebGPU', { error: summarizeError(error) }));
}

function currentModelName() {
  return elements.operation.value === 'swin2sr' ? SWIN_MODEL : TEXT_IMAGE_MODEL;
}

function showState(state) {
  elements.empty.hidden = state !== 'empty';
  elements.loading.hidden = state !== 'loading';
  elements.error.hidden = state !== 'error';
  elements.output.hidden = state !== 'output';
}

function updateRunButton() {
  if (busy) return;
  const hasInput = elements.operation.value === 'swin2sr'
    ? Boolean(selectedFile)
    : Boolean(elements.prompt.value.trim());
  elements.runButton.disabled = !hasInput;
  elements.runLabel.textContent = elements.operation.value === 'swin2sr'
    ? (selectedFile ? 'Aumenta risoluzione 2×' : 'Scegli un’immagine')
    : (elements.prompt.value.trim() ? 'Genera immagine' : 'Scrivi un prompt');
}

function setBusy(value) {
  busy = value;
  elements.operation.disabled = value;
  elements.sourceImage.disabled = value;
  elements.prompt.disabled = value;
  elements.runButton.disabled = value || elements.runButton.disabled;
  if (!value) updateRunButton();
}

function setProgress(info) {
  if (info?.file && Number.isFinite(info.loaded) && Number.isFinite(info.total)) {
    const loaded = Math.max(0, info.loaded);
    const previous = memoryState.downloaded.get(info.file) ?? 0;
    memoryState.downloaded.set(info.file, Math.max(previous, info.total, loaded));
    updateMemoryBadge();
    logEvent('debug', 'Download modello', { model: currentModelName(), file: info.file, loadedBytes: loaded, totalBytes: info.total, status: info.status });
  }
  if (info?.status === 'progress_total' && Number.isFinite(info.progress)) {
    const progress = Math.max(0, Math.min(100, info.progress));
    elements.progressBar.style.width = `${progress}%`;
    elements.progressLabel.textContent = `Download modello · ${Math.round(progress)}%`;
  } else if (info?.status === 'progress' && info.file) {
    elements.progressLabel.textContent = `Download: ${info.file}`;
  } else if (info?.status === 'ready') {
    elements.progressBar.style.width = '100%';
    elements.progressLabel.textContent = 'Modello pronto';
    logEvent('info', 'Peso modello pronto', { model: currentModelName(), file: info.file, fileSize: info.file_size, status: info.status });
  }
}

async function getSwinPipeline() {
  if (!swinPipelinePromise) {
    swinPipelinePromise = (async () => {
      logEvent('info', 'Caricamento modello avviato', { model: SWIN_MODEL, device: navigator.gpu ? 'webgpu' : 'wasm' });
      const { pipeline } = await transformersModulePromise;
      const webgpu = Boolean(navigator.gpu);
      const model = await pipeline('image-to-image', SWIN_MODEL, {
        device: webgpu ? 'webgpu' : 'wasm',
        dtype: webgpu ? 'fp32' : 'q8',
        progress_callback: setProgress,
      });
      elements.runtimeBadge.classList.toggle('gpu', webgpu);
      elements.runtimeBadge.innerHTML = `<span class="device-dot"></span>${webgpu ? 'WebGPU · Swin2SR' : 'CPU · Swin2SR'}`;
      logEvent('info', 'Modello pronto', { model: SWIN_MODEL, device: webgpu ? 'webgpu' : 'wasm' });
      return model;
    })().catch((error) => {
      logEvent('error', 'Caricamento modello fallito', { model: SWIN_MODEL, error: summarizeError(error) });
      swinPipelinePromise = null;
      throw error;
    });
  }
  return swinPipelinePromise;
}

async function getTextImageModel() {
  if (!navigator.gpu) {
    throw new Error('La generazione da testo richiede WebGPU. Usa un browser recente e verifica che l’accelerazione GPU sia attiva.');
  }
  if (!textImageModelPromise || !textImageProcessorPromise) {
    const janusDevices = {
      prepare_inputs_embeds: 'wasm',
      language_model: 'webgpu',
      lm_head: 'webgpu',
      gen_head: 'webgpu',
      gen_img_embeds: 'webgpu',
      image_decode: 'webgpu',
    };
    const janusDtypes = {
      prepare_inputs_embeds: 'fp32',
      language_model: 'q4',
      lm_head: 'fp32',
      gen_head: 'fp32',
      gen_img_embeds: 'fp32',
      image_decode: 'fp32',
    };
    logEvent('info', 'Caricamento modello avviato', { model: TEXT_IMAGE_MODEL, devices: janusDevices, dtypes: janusDtypes });
    const loading = transformersModulePromise.then(async ({ AutoProcessor, MultiModalityCausalLM }) => {
      const [processor, model] = await Promise.all([
        AutoProcessor.from_pretrained(TEXT_IMAGE_MODEL),
        MultiModalityCausalLM.from_pretrained(TEXT_IMAGE_MODEL, {
          device: janusDevices,
          dtype: janusDtypes,
          progress_callback: setProgress,
        }),
      ]);
      logEvent('info', 'Modello e processor pronti', { model: TEXT_IMAGE_MODEL, devices: janusDevices, dtypes: janusDtypes });
      return { processor, model };
    }).catch((error) => {
      logEvent('error', 'Caricamento modello fallito', { model: TEXT_IMAGE_MODEL, devices: janusDevices, dtypes: janusDtypes, error: summarizeError(error) });
      throw error;
    });
    textImageProcessorPromise = loading.then(({ processor }) => processor).catch((error) => {
      textImageModelPromise = null;
      textImageProcessorPromise = null;
      throw error;
    });
    textImageModelPromise = loading.then(({ model }) => model).catch((error) => {
      textImageModelPromise = null;
      textImageProcessorPromise = null;
      throw error;
    });
  }
  const [processor, model] = await Promise.all([textImageProcessorPromise, textImageModelPromise]);
  elements.runtimeBadge.classList.add('gpu');
  elements.runtimeBadge.innerHTML = '<span class="device-dot"></span>WebGPU + WASM · Janus Pro';
  return { processor, model };
}

async function showSwinResult(image) {
  const blob = await image.toBlob('image/png');
  const bitmap = await createImageBitmap(blob);
  elements.canvas.width = bitmap.width;
  elements.canvas.height = bitmap.height;
  elements.canvas.getContext('2d').drawImage(bitmap, 0, 0);
  bitmap.close();
}

async function finishResult() {
  const blob = await new Promise((resolve, reject) => {
    elements.canvas.toBlob((value) => value ? resolve(value) : reject(new Error('Non riesco a preparare il PNG.')), 'image/png');
  });
  if (resultUrl) URL.revokeObjectURL(resultUrl);
  resultUrl = URL.createObjectURL(blob);
  elements.download.href = resultUrl;
  elements.resultTitle.textContent = 'Immagine pronta';
  showState('output');
}

async function runSwin() {
  elements.loadingTitle.textContent = 'Aumento la risoluzione';
  elements.loadingMessage.textContent = 'Swin2SR ricostruisce la foto a risoluzione doppia.';
  elements.progressLabel.textContent = 'Caricamento Swin2SR';
  const [model, { RawImage }] = await Promise.all([
    getSwinPipeline(),
    transformersModulePromise,
  ]);
  const source = await RawImage.read(selectedFile);
  logEvent('info', 'Inferenza avviata', { model: SWIN_MODEL, input: { width: source.width, height: source.height }, runtime: 'webgpu-or-wasm' });
  const output = await model(source);
  logEvent('info', 'Inferenza completata', { model: SWIN_MODEL, output: { width: output.width, height: output.height } });
  await showSwinResult(output);
}

async function runTextToImage() {
  const prompt = elements.prompt.value.trim();
  if (!prompt) throw new Error('Scrivi una descrizione prima di generare.');
  elements.loadingTitle.textContent = 'Preparo Janus Pro';
  elements.loadingMessage.textContent = 'Il modello quantizzato si scarica al primo uso e viene poi riutilizzato in questa scheda.';
  elements.progressLabel.textContent = 'Caricamento Janus Pro 1B';
  const { processor, model } = await getTextImageModel();
  elements.loadingTitle.textContent = 'Genero l’immagine';
  elements.loadingMessage.textContent = 'L’inferenza avviene sulla GPU del browser.';
  elements.progressBar.style.width = '100%';
  elements.progressLabel.textContent = 'Inferenza WebGPU in corso';
  let inputs;
  try {
    inputs = await processor([{ role: '<|User|>', content: prompt }], { chat_template: 'text_to_image' });
    const numImageTokens = processor.num_image_tokens;
    logEvent('info', 'Inferenza avviata', { model: TEXT_IMAGE_MODEL, runtime: 'webgpu + wasm vision', promptLength: prompt.length });
    const images = await model.generate_images({
      ...inputs,
      min_new_tokens: numImageTokens,
      max_new_tokens: numImageTokens,
      do_sample: true,
    });
    logEvent('info', 'Inferenza completata', { model: TEXT_IMAGE_MODEL, outputCount: images?.length });
    if (!images?.[0]) throw new Error('Il modello non ha restituito un’immagine.');
    await showSwinResult(images[0]);
  } finally {
    for (const tensor of Object.values(inputs ?? {})) tensor?.dispose?.();
  }
}

elements.operation.addEventListener('change', () => {
  const isSwin = elements.operation.value === 'swin2sr';
  elements.sourceControls.hidden = !isSwin;
  elements.promptControls.hidden = isSwin;
  elements.resultTitle.textContent = isSwin ? 'Super-risoluzione 2×' : 'Generazione';
  elements.runtimeBadge.innerHTML = `<span class="device-dot"></span>${navigator.gpu ? 'WebGPU disponibile' : 'CPU · WASM'}`;
  showState('empty');
  updateRunButton();
});

elements.sourceImage.addEventListener('change', () => {
  const file = elements.sourceImage.files?.[0];
  if (!file) return;
  if (file.size > MAX_FILE_SIZE) {
    elements.sourceImage.value = '';
    showState('error');
    elements.errorMessage.textContent = 'L’immagine supera il limite di 20 MB.';
    return;
  }
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  elements.sourcePreview.src = previewUrl;
  elements.sourcePreviewWrap.hidden = false;
  updateRunButton();
});

elements.prompt.addEventListener('input', updateRunButton);
elements.runButton.addEventListener('click', async () => {
  setBusy(true);
  elements.progressBar.style.width = '0%';
  elements.resultTitle.textContent = 'Elaborazione';
  showState('loading');
  try {
    if (elements.operation.value === 'swin2sr') await runSwin();
    else await runTextToImage();
    await finishResult();
  } catch (error) {
    logEvent('error', 'Operazione fallita', { model: currentModelName(), operation: elements.operation.value, error: summarizeError(error) });
    elements.errorMessage.textContent = error instanceof Error ? error.message : String(error);
    elements.errorMessage.title = error?.stack ?? String(error);
    elements.resultTitle.textContent = 'Errore';
    showState('error');
  } finally {
    setBusy(false);
  }
});

if (navigator.gpu) {
  elements.runtimeBadge.classList.add('gpu');
  elements.runtimeBadge.innerHTML = '<span class="device-dot"></span>WebGPU disponibile';
} else {
  elements.runtimeBadge.classList.add('cpu');
  elements.runtimeBadge.innerHTML = '<span class="device-dot"></span>CPU · WASM';
}

navigator.gpu?.addEventListener?.('uncapturederror', (event) => logEvent('error', 'WebGPU uncaptured error globale', { model: currentModelName(), error: summarizeError(event.error) }));
window.addEventListener('error', (event) => logEvent('error', 'Errore JavaScript', { message: event.message, filename: event.filename, line: event.lineno, column: event.colno, error: summarizeError(event.error) }));
window.addEventListener('unhandledrejection', (event) => logEvent('error', 'Promise rejection non gestita', { reason: summarizeError(event.reason), model: currentModelName() }));
setInterval(() => {
  const heap = performance.memory?.usedJSHeapSize;
  if (Number.isFinite(heap)) memoryState.runtimeBytes = heap;
  updateMemoryBadge();
}, 2000);
instrumentWebGPU();
updateMemoryBadge();
updateRunButton();
