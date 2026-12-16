const {
  AutoProcessor,
  AutoTokenizer,
  Florence2ForConditionalGeneration,
  env,
  pipeline,
  RawImage,
} = await (async () => {
  const { installRuntimeMetrics } = await import('../runtime-metrics.js');
  installRuntimeMetrics();
  const { installModelOpfs } = await import('../model-opfs.js');
  await installModelOpfs();
  return import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1');
})();

const MODEL_ID = 'Xenova/vit-base-patch16-224';
const ADULT_MODEL_ID = 'onnx-community/nsfw_image_detection-ONNX';
const PORN_MODEL_ID = 'onnx-community/nsfw-classifier-ONNX';
const CAPTION_MODEL_ID = 'onnx-community/Florence-2-base-ft';
const MAX_FILE_SIZE = 20 * 1024 * 1024;

const elements = {
  input: document.querySelector('#file-input'),
  dropzone: document.querySelector('#dropzone'),
  dropzoneContent: document.querySelector('#dropzone-content'),
  previewWrap: document.querySelector('#preview-wrap'),
  preview: document.querySelector('#preview'),
  imageMeta: document.querySelector('#image-meta'),
  imageName: document.querySelector('#image-name'),
  imageSize: document.querySelector('#image-size'),
  removeImage: document.querySelector('#remove-image'),
  classifyButton: document.querySelector('#classify-button'),
  deviceBadge: document.querySelector('#device-badge'),
  modelMemory: document.querySelector('#model-memory'),
  emptyState: document.querySelector('#empty-state'),
  loadingState: document.querySelector('#loading-state'),
  loadingTitle: document.querySelector('#loading-title'),
  loadingMessage: document.querySelector('#loading-message'),
  progressBar: document.querySelector('#load-progress-bar'),
  progressLabel: document.querySelector('#load-progress-label'),
  errorState: document.querySelector('#error-state'),
  errorMessage: document.querySelector('#error-message'),
  resultsState: document.querySelector('#results-state'),
  topLabel: document.querySelector('#top-label'),
  topScore: document.querySelector('#top-score'),
  adultLabel: document.querySelector('#adult-label'),
  adultDetail: document.querySelector('#adult-detail'),
  pornScore: document.querySelector('#porn-score'),
  pornDetail: document.querySelector('#porn-detail'),
  captionText: document.querySelector('#caption-text'),
  rankList: document.querySelector('#rank-list'),
};

let selectedFile = null;
let previewUrl = null;
let classifierPromise = null;
let adultClassifierPromise = null;
let pornClassifierPromise = null;
let captionerPromise = null;
let processorPromise = null;
let tokenizerPromise = null;
let activeDevice = null;
let modelMemoryBaseline = null;
let modelsReady = false;

env.allowLocalModels = false;
env.useBrowserCache = true;

function setDevice(device, label) {
  activeDevice = device;
  elements.deviceBadge.classList.toggle('gpu', device === 'webgpu');
  elements.deviceBadge.classList.toggle('cpu', device === 'wasm');
  elements.deviceBadge.innerHTML = `<span class="device-dot"></span>${label}`;
}

function formatMemory(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return null;
  return bytes >= 1024 ** 3
    ? `${(bytes / 1024 ** 3).toFixed(1)} GB`
    : `${Math.max(1, Math.round(bytes / 1024 ** 2))} MB`;
}

function updateModelMemory(ready = false) {
  const memory = performance.memory;
  const used = memory && Number.isFinite(memory.usedJSHeapSize)
    ? Math.max(0, memory.usedJSHeapSize - (modelMemoryBaseline ?? 0))
    : null;
  const amount = formatMemory(used);
  elements.modelMemory.innerHTML = `<span class="live-dot"></span>${amount ? `Modello · ~${amount}` : `Modello · ${ready ? 'caricato' : 'in attesa'}`}`;
  elements.modelMemory.title = amount
    ? 'Stima dell’aumento di memoria JavaScript della pagina; la memoria GPU non è inclusa.'
    : 'Chrome non espone la memoria del modello in questa pagina.';
}

function disposeTensors(value, disposed = new WeakSet()) {
  if (!value || typeof value !== 'object' || disposed.has(value)) return;
  disposed.add(value);
  if (typeof value.dispose === 'function') {
    value.dispose();
    return;
  }
  for (const child of Object.values(value)) disposeTensors(child, disposed);
}

async function classifyImage(classifier, image, topK = 5) {
  let inputs;
  let outputs;
  try {
    inputs = await classifier.processor(image);
    outputs = await classifier.model(inputs);
    const logits = outputs.logits;
    const values = logits.data;
    const classCount = logits.dims.at(-1);
    const offset = values.length - classCount;
    const maxLogit = Math.max(...values.slice(offset));
    const exponentials = Array.from(values.slice(offset), (value) => Math.exp(value - maxLogit));
    const total = exponentials.reduce((sum, value) => sum + value, 0);
    const labels = classifier.model.config.id2label;
    return exponentials
      .map((value, index) => ({
        label: labels?.[index] ?? `LABEL_${index}`,
        score: value / total,
      }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
  } finally {
    disposeTensors(outputs);
    disposeTensors(inputs);
  }
}

function formatBytes(bytes) {
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function showState(state) {
  elements.emptyState.hidden = state !== 'empty';
  elements.loadingState.hidden = state !== 'loading';
  elements.errorState.hidden = state !== 'error';
  elements.resultsState.hidden = state !== 'results';
}

function setProgress(info) {
  if (!info || typeof info !== 'object') return;
  if (info.status === 'progress_total' && Number.isFinite(info.progress)) {
    const progress = Math.max(0, Math.min(100, info.progress));
    elements.progressBar.style.width = `${progress}%`;
    elements.progressLabel.textContent = `Download modello · ${Math.round(progress)}%`;
  } else if (info.status === 'progress' && info.file) {
    elements.progressLabel.textContent = `Download: ${info.file}`;
  } else if (info.status === 'ready') {
    elements.progressBar.style.width = '100%';
    elements.progressLabel.textContent = 'Modello pronto';
  }
}

async function loadClassifier(device, dtype) {
  return pipeline('image-classification', MODEL_ID, {
    device,
    dtype,
    progress_callback: setProgress,
  });
}

async function getClassifier() {
  if (classifierPromise) return classifierPromise;
  const canUseWebGPU = !!navigator.gpu;
  classifierPromise = (async () => {
    if (canUseWebGPU) {
      try {
        elements.loadingTitle.textContent = 'Avvio della GPU';
        elements.loadingMessage.textContent = 'Carico il modello ottimizzato per WebGPU.';
        const model = await loadClassifier('webgpu', 'fp32');
        setDevice('webgpu', 'WebGPU · FP32');
        return model;
      } catch (error) {
        console.warn('WebGPU non disponibile, provo WASM su CPU.', error);
        elements.loadingTitle.textContent = 'Passo alla CPU';
        elements.loadingMessage.textContent = 'WebGPU non è disponibile in questo browser o per questo modello.';
        elements.progressBar.style.width = '0%';
        elements.progressLabel.textContent = 'Fallback CPU · WASM q8';
      }
    }
    const model = await loadClassifier('wasm', 'q8');
    setDevice('wasm', 'CPU · WASM');
    return model;
  })().catch((error) => {
    classifierPromise = null;
    throw error;
  });
  return classifierPromise;
}

async function getAdultClassifier() {
  if (!adultClassifierPromise) {
    adultClassifierPromise = pipeline('image-classification', ADULT_MODEL_ID, {
      device: 'wasm',
      dtype: 'q8',
      progress_callback: setProgress,
    }).catch((error) => {
      adultClassifierPromise = null;
      throw error;
    });
  }
  return adultClassifierPromise;
}

async function getPornClassifier() {
  if (!pornClassifierPromise) {
    pornClassifierPromise = pipeline('image-classification', PORN_MODEL_ID, {
      device: 'wasm',
      dtype: 'q8',
      progress_callback: setProgress,
    }).catch((error) => {
      pornClassifierPromise = null;
      throw error;
    });
  }
  return pornClassifierPromise;
}

async function getCaptioner() {
  if (!captionerPromise) {
    captionerPromise = (async () => {
      if (navigator.gpu) {
        try {
          return await Florence2ForConditionalGeneration.from_pretrained(CAPTION_MODEL_ID, {
            device: 'webgpu',
            dtype: {
              embed_tokens: 'fp16',
              vision_encoder: 'fp16',
              encoder_model: 'q4',
              decoder_model_merged: 'q4',
            },
            progress_callback: setProgress,
          });
        } catch (error) {
          console.warn('Florence-2 WebGPU non disponibile, provo WASM q8.', error);
          elements.progressBar.style.width = '0%';
          elements.progressLabel.textContent = 'Fallback CPU · WASM q8';
        }
      }
      return Florence2ForConditionalGeneration.from_pretrained(CAPTION_MODEL_ID, {
        device: 'wasm',
        dtype: 'q8',
        progress_callback: setProgress,
      });
    })().catch((error) => {
      captionerPromise = null;
      throw error;
    });
  }
  return captionerPromise;
}

async function getFlorenceProcessor() {
  if (!processorPromise) {
    processorPromise = AutoProcessor.from_pretrained(CAPTION_MODEL_ID).catch((error) => {
      processorPromise = null;
      throw error;
    });
  }
  return processorPromise;
}

async function getFlorenceTokenizer() {
  if (!tokenizerPromise) {
    tokenizerPromise = AutoTokenizer.from_pretrained(CAPTION_MODEL_ID).catch((error) => {
      tokenizerPromise = null;
      throw error;
    });
  }
  return tokenizerPromise;
}

async function showGpuType() {
  if (!navigator.gpu) return;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    const info = adapter?.info;
    const gpuName = [info?.vendor, info?.architecture, info?.device]
      .filter((value) => typeof value === 'string' && value.trim())
      .filter((value, index, values) => values.indexOf(value) === index)
      .join(' ');
    if (gpuName && activeDevice !== 'wasm') setDevice('webgpu', `GPU · ${gpuName}`);
  } catch {
    // I browser possono nascondere le informazioni identificative dell’adapter.
  }
}

async function describeImage(image) {
  const [model, processor, tokenizer] = await Promise.all([
    getCaptioner(),
    getFlorenceProcessor(),
    getFlorenceTokenizer(),
  ]);
  const task = '<MORE_DETAILED_CAPTION>';
  const prompts = processor.construct_prompts(task);
  let visionInputs;
  let textInputs;
  let generatedIds;
  try {
    [visionInputs, textInputs] = await Promise.all([
      processor(image),
      tokenizer(prompts),
    ]);
    generatedIds = await model.generate({
      ...textInputs,
      ...visionInputs,
      max_new_tokens: 100,
    });
    const generatedText = tokenizer.batch_decode(generatedIds, { skip_special_tokens: false })[0];
    const processed = processor.post_process_generation(generatedText, task, image.size);
    return processed?.[task]?.trim() || generatedText.trim();
  } finally {
    disposeTensors(generatedIds);
    disposeTensors(textInputs);
    disposeTensors(visionInputs);
  }
}

function setFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    showError('Seleziona un file immagine valido.');
    return;
  }
  if (file.size > MAX_FILE_SIZE) {
    showError('L’immagine supera il limite di 20 MB.');
    return;
  }

  if (previewUrl) URL.revokeObjectURL(previewUrl);
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  elements.preview.src = previewUrl;
  elements.dropzoneContent.hidden = true;
  elements.previewWrap.hidden = false;
  elements.imageMeta.hidden = false;
  elements.imageName.textContent = file.name;
  elements.imageSize.textContent = formatBytes(file.size);
  elements.classifyButton.disabled = false;
  elements.input.value = '';
  showState('empty');
}

function clearFile() {
  selectedFile = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  elements.preview.removeAttribute('src');
  elements.dropzoneContent.hidden = false;
  elements.previewWrap.hidden = true;
  elements.imageMeta.hidden = true;
  elements.classifyButton.disabled = true;
  showState('empty');
}

function showError(message) {
  elements.errorMessage.textContent = message;
  showState('error');
}

function renderResults(results, adultResults, pornResults, caption) {
  if (!Array.isArray(results) || results.length === 0) {
    showError('Il modello non ha restituito classi per questa immagine.');
    return;
  }
  const top = results[0];
  const nsfwResult = adultResults?.find((item) => item.label.toLowerCase() === 'nsfw');
  const nsfwScore = nsfwResult?.score ?? 0;
  const pornResult = pornResults?.find((item) => item.label.toLowerCase() === 'porn');
  const adultCategories = ['porn', 'hentai', 'sexy'];
  const bestAdultResult = pornResults?.find((item) => adultCategories.includes(item.label.toLowerCase()));
  const pornScore = pornResult?.score ?? 0;
  const nsfwDetected = nsfwScore >= 0.5 || (bestAdultResult?.score ?? 0) >= 0.5;
  const pornDetected = pornScore >= 0.5;
  elements.adultLabel.textContent = pornDetected
    ? 'Probabile pornografia rilevata'
    : nsfwDetected
      ? 'Probabile contenuto adulto / NSFW'
      : 'Nessun contenuto NSFW rilevato';
  elements.adultDetail.textContent = nsfwResult
    ? 'Due modelli ONNX · soglia indicativa 50% · WASM q8'
    : 'Nessun risultato dal modello NSFW';
  elements.pornScore.textContent = `Porn ${(pornScore * 100).toFixed(1)}%`;
  const categoryScores = ['hentai', 'sexy', 'neutral', 'drawings']
    .map((label) => pornResults?.find((item) => item.label.toLowerCase() === label))
    .filter(Boolean)
    .map((item) => `${item.label} ${(item.score * 100).toFixed(0)}%`);
  elements.pornDetail.textContent = pornResults?.length
    ? `NSFW ${(nsfwScore * 100).toFixed(0)}% · ${categoryScores.join(' · ')}`
    : 'Classi porn / hentai / sexy non disponibili';
  const captionPrefix = pornDetected
    ? 'Possibile contenuto pornografico. '
    : nsfwDetected
      ? 'Possibile nudità o altro contenuto adulto. '
      : '';
  elements.captionText.textContent = `${captionPrefix}${caption || 'Descrizione non disponibile.'}`;
  elements.topLabel.textContent = top.label;
  elements.topScore.textContent = `${(top.score * 100).toFixed(1)}%`;
  elements.rankList.replaceChildren();

  for (const [index, result] of results.slice(0, 5).entries()) {
    const row = document.createElement('div');
    row.className = 'rank-row';
    const number = document.createElement('span');
    number.className = 'rank-number';
    number.textContent = String(index + 1).padStart(2, '0');
    const labelWrap = document.createElement('div');
    labelWrap.className = 'rank-label-wrap';
    const label = document.createElement('span');
    label.className = 'rank-label';
    label.textContent = result.label;
    const track = document.createElement('div');
    track.className = 'rank-track';
    const fill = document.createElement('span');
    fill.style.width = `${Math.max(0, Math.min(100, result.score * 100))}%`;
    track.append(fill);
    labelWrap.append(label, track);
    const score = document.createElement('span');
    score.className = 'rank-score';
    score.textContent = `${(result.score * 100).toFixed(1)}%`;
    row.append(number, labelWrap, score);
    elements.rankList.append(row);
  }
  showState('results');
}

elements.input.addEventListener('change', (event) => setFile(event.target.files?.[0]));
elements.removeImage.addEventListener('click', clearFile);
elements.dropzone.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    elements.input.click();
  }
});

for (const eventName of ['dragenter', 'dragover']) {
  elements.dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropzone.classList.add('is-dragging');
  });
}
for (const eventName of ['dragleave', 'drop']) {
  elements.dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropzone.classList.remove('is-dragging');
  });
}
elements.dropzone.addEventListener('drop', (event) => setFile(event.dataTransfer?.files?.[0]));

elements.classifyButton.addEventListener('click', async () => {
  if (!selectedFile) return;
  const fileToClassify = selectedFile;
  elements.classifyButton.disabled = true;
  elements.classifyButton.querySelector('span').textContent = 'Classificazione in corso…';
  elements.loadingTitle.textContent = 'Preparo il modello';
  elements.loadingMessage.textContent = 'Al primo avvio il download può richiedere qualche minuto.';
  elements.progressBar.style.width = '0%';
  elements.progressLabel.textContent = 'Avvio…';
  showState('loading');

  try {
    const classifier = await getClassifier();
    elements.loadingTitle.textContent = 'Analizzo l’immagine';
    elements.loadingMessage.textContent = activeDevice === 'webgpu'
      ? 'Classificazione generale accelerata dalla GPU.'
      : 'Classificazione generale sulla CPU.';
    elements.progressBar.style.width = '100%';
    elements.progressLabel.textContent = 'Inferenza in corso…';
    // Passa il Blob originale al decoder immagine. Evita di ricostruire
    // l'input dal blob URL usato soltanto per l'anteprima.
    const image = await RawImage.read(fileToClassify);
    elements.loadingMessage.textContent = `Immagine decodificata: ${image.width} × ${image.height}px.`;
    elements.loadingTitle.textContent = modelsReady ? 'Analizzo l’immagine' : 'Carico i modelli';
    elements.loadingMessage.textContent = modelsReady
      ? 'Modelli già in memoria: classificazione e descrizione procedono insieme.'
      : 'Al primo avvio i modelli vengono caricati una volta e restano pronti per le prossime immagini.';
    elements.progressBar.style.width = modelsReady ? '100%' : '0%';
    elements.progressLabel.textContent = modelsReady ? 'Modelli pronti · inferenza in corso' : 'Primo caricamento dei modelli';
    const [results, caption, adultResults, pornResults] = await Promise.all([
      classifyImage(classifier, image),
      describeImage(image),
      getAdultClassifier().then((model) => classifyImage(model, image)),
      getPornClassifier().then((model) => classifyImage(model, image)),
    ]);
    renderResults(results, adultResults, pornResults, caption);
    modelsReady = true;
    updateModelMemory(true);
  } catch (error) {
    console.error(error);
    showError(error instanceof Error ? error.message : String(error));
  } finally {
    elements.classifyButton.disabled = !selectedFile;
    elements.classifyButton.querySelector('span').textContent = 'Classifica immagine';
  }
});

modelMemoryBaseline = performance.memory?.usedJSHeapSize ?? null;
if (navigator.gpu) setDevice('webgpu', 'WebGPU · disponibile');
else setDevice('wasm', 'CPU · WASM');
updateModelMemory();
if (performance.memory) setInterval(() => updateModelMemory(modelsReady), 2000);
showGpuType();
