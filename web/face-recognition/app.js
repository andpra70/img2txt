import { installRuntimeMetrics } from '../runtime-metrics.js';
import { installModelOpfs } from '../model-opfs.js';

installRuntimeMetrics();

const MODEL_URLS = {
  yunet: 'https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx',
  sface: 'https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx',
};
const MODEL_FILES = { yunet: 'yunet.onnx', sface: 'sface.onnx' };
const elements = {
  inputs: [document.querySelector('#face-a'), document.querySelector('#face-b')],
  previews: [document.querySelector('#preview-a'), document.querySelector('#preview-b')],
  hints: [document.querySelector('#hint-a'), document.querySelector('#hint-b')],
  compare: document.querySelector('#compare'),
  clear: document.querySelector('#clear'),
  status: document.querySelector('#status'),
  score: document.querySelector('#score'),
  message: document.querySelector('#message'),
  log: document.querySelector('#log'),
};
let openCvPromise;
let runtimePromise;
let previewUrls = [null, null];
let busy = false;

function log(message, details) {
  const line = `${new Date().toLocaleTimeString()} · ${message}${details ? ` · ${details}` : ''}`;
  elements.log.textContent = `${line}\n${elements.log.textContent}`.slice(0, 2500);
  console.info('[face-match]', message, details ?? '');
}

function setStatus(status, message = '') {
  elements.status.textContent = status;
  elements.message.textContent = message;
}

function updateButton() {
  elements.compare.disabled = busy || !elements.inputs.every((input) => input.files?.[0]);
}

function setImage(index, file) {
  if (previewUrls[index]) URL.revokeObjectURL(previewUrls[index]);
  previewUrls[index] = URL.createObjectURL(file);
  elements.previews[index].src = previewUrls[index];
  elements.previews[index].hidden = false;
  elements.hints[index].hidden = true;
  elements.inputs[index].dataset.name = file.name;
  updateButton();
}

for (const [index, input] of elements.inputs.entries()) {
  input.addEventListener('change', () => {
    const file = input.files?.[0];
    if (file) setImage(index, file);
  });
  const drop = input.closest('.face-drop');
  drop.addEventListener('dragover', (event) => { event.preventDefault(); drop.classList.add('is-dragging'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('is-dragging'));
  drop.addEventListener('drop', (event) => {
    event.preventDefault();
    drop.classList.remove('is-dragging');
    const file = [...(event.dataTransfer?.files ?? [])].find((item) => item.type.startsWith('image/'));
    if (!file) return;
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
    setImage(index, file);
  });
}

function loadOpenCv() {
  if (!openCvPromise) {
    openCvPromise = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.async = true;
      script.crossOrigin = 'anonymous';
      script.src = 'https://docs.opencv.org/5.x/opencv.js';
      script.onerror = () => reject(new Error('Download OpenCV.js non riuscito. Controlla la connessione al CDN.'));
      script.onload = () => {
        const startedAt = Date.now();
        const poll = () => {
          const cv = globalThis.cv;
          if (cv?.Mat && cv?.FaceDetectorYN && cv?.readNetFromONNX) return resolve(cv);
          if (Date.now() - startedAt > 90000) return reject(new Error('OpenCV.js è stato caricato ma il runtime WebAssembly o FaceDetectorYN non è pronto.'));
          setTimeout(poll, 50);
        };
        poll();
      };
      document.head.append(script);
    }).catch((error) => {
      openCvPromise = null;
      throw error;
    });
  }
  return openCvPromise;
}

async function downloadModel(cv, key) {
  const fileName = MODEL_FILES[key];
  try {
    cv.FS_unlink(`/${fileName}`);
  } catch { /* Il file non esiste ancora nel filesystem virtuale. */ }
  const response = await fetch(MODEL_URLS[key]);
  if (!response.ok) throw new Error(`Download ${key} fallito: HTTP ${response.status}`);
  const total = Number(response.headers.get('content-length')) || 0;
  const reader = response.body?.getReader();
  let bytes;
  if (reader) {
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      if (total) setStatus(`Scarico ${key}`, `${Math.round(loaded * 100 / total)}% · ${fileName}`);
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
  }
  cv.FS_createDataFile('/', fileName, bytes, true, false, false);
  log(`Modello ${key} pronto`, `${(bytes.byteLength / 1024 / 1024).toFixed(1)} MB${globalThis.modelOpfs?.supported ? ' · OPFS attivo' : ''}`);
}

async function getRuntime() {
  if (!runtimePromise) {
    runtimePromise = (async () => {
      await installModelOpfs();
      setStatus('Avvio OpenCV.js', 'Inizializzo il runtime WebAssembly.');
      const cv = await loadOpenCv();
      setStatus('Carico i modelli', 'YuNet rileva il volto; SFace calcola il descrittore biometrico.');
      await downloadModel(cv, 'yunet');
      await downloadModel(cv, 'sface');
      const detector = new cv.FaceDetectorYN(MODEL_FILES.yunet, '', new cv.Size(320, 320), 0.8, 0.3, 5000);
      const aligned = Boolean(cv.FaceRecognizerSF?.create);
      const recognizer = aligned
        ? cv.FaceRecognizerSF.create(MODEL_FILES.sface, '')
        : cv.readNetFromONNX(MODEL_FILES.sface);
      if (!detector || !recognizer) throw new Error('OpenCV non ha creato i runtime YuNet e SFace.');
      setStatus('Modelli pronti', aligned
        ? 'OpenCV allinea i volti usando i cinque landmarks prima del confronto.'
        : 'Runtime OpenCV.js senza FaceRecognizerSF: uso il descrittore SFace sul ritaglio del volto.');
      return { cv, detector, recognizer, aligned };
    })().catch((error) => {
      runtimePromise = null;
      throw error;
    });
  }
  return runtimePromise;
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('Impossibile leggere una delle immagini selezionate.'));
    image.src = url;
  });
}

function faceVector(runtime, image, label) {
  const { cv, detector, recognizer, aligned } = runtime;
  let rgba;
  let bgr;
  let faces;
  let face;
  let faceRow;
  let alignedFace;
  let blob;
  let vector;
  try {
    rgba = cv.imread(image);
    bgr = new cv.Mat();
    cv.cvtColor(rgba, bgr, cv.COLOR_RGBA2BGR);
    detector.setInputSize(new cv.Size(bgr.cols, bgr.rows));
    faces = new cv.Mat();
    detector.detect(bgr, faces);
    if (!faces.rows) throw new Error(`YuNet non ha trovato un volto in ${label}.`);
    const row = faces.data32F;
    if (aligned) {
      faceRow = faces.row(0);
      alignedFace = recognizer.alignCrop(bgr, faceRow);
      vector = recognizer.feature(alignedFace);
      return new Float32Array(vector.data32F);
    }
    const x = Math.max(0, Math.floor(row[0]));
    const y = Math.max(0, Math.floor(row[1]));
    const right = Math.min(bgr.cols, Math.ceil(row[0] + row[2]));
    const bottom = Math.min(bgr.rows, Math.ceil(row[1] + row[3]));
    if (right <= x || bottom <= y) throw new Error(`Il volto rilevato in ${label} non ha un riquadro valido.`);
    face = bgr.roi(new cv.Rect(x, y, right - x, bottom - y));
    blob = cv.blobFromImage(face, 1, new cv.Size(112, 112), new cv.Scalar(0, 0, 0, 0), true, false);
    recognizer.setInput(blob);
    vector = recognizer.forward();
    return new Float32Array(vector.data32F);
  } finally {
    vector?.delete();
    alignedFace?.delete();
    faceRow?.delete();
    blob?.delete();
    face?.delete();
    faces?.delete();
    bgr?.delete();
    rgba?.delete();
  }
}

function cosineSimilarity(a, b) {
  if (a.length !== b.length || !a.length) throw new Error('I descrittori SFace non hanno dimensioni compatibili.');
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

elements.compare.addEventListener('click', async () => {
  busy = true;
  elements.compare.disabled = true;
  elements.score.textContent = '…';
  try {
    const [imageA, imageB] = await Promise.all(previewUrls.map(loadImage));
    const runtime = await getRuntime();
    setStatus('Confronto in corso', 'Rilevo e confronto i due volti sul dispositivo.');
    const vectorA = faceVector(runtime, imageA, 'primo immagine');
    const vectorB = faceVector(runtime, imageB, 'seconda immagine');
    const similarity = cosineSimilarity(vectorA, vectorB);
    elements.score.textContent = similarity.toFixed(3);
    if (runtime.aligned) {
      const sameLikely = similarity >= 0.363;
      setStatus(sameLikely ? 'Somiglianza sopra soglia' : 'Somiglianza sotto soglia', `Coseno ${similarity.toFixed(3)} · soglia OpenCV 0,363. È una stima e non conferma l’identità di una persona.`);
    } else {
      setStatus('Similarità coseno', `Coseno ${similarity.toFixed(3)} · OpenCV.js usa il percorso DNN compatibile senza allineamento integrato. Il punteggio non è calibrato come verifica d’identità.`);
    }
    log('Confronto completato', `cosine=${similarity.toFixed(4)} threshold=0.363`);
  } catch (error) {
    elements.score.textContent = '—';
    setStatus('Confronto non riuscito', error.message || String(error));
    log('Errore durante il confronto', error.stack || error.message || String(error));
  } finally {
    busy = false;
    updateButton();
  }
});

elements.clear.addEventListener('click', () => {
  for (const [index, input] of elements.inputs.entries()) {
    input.value = '';
    elements.previews[index].hidden = true;
    elements.previews[index].removeAttribute('src');
    elements.hints[index].hidden = false;
    if (previewUrls[index]) URL.revokeObjectURL(previewUrls[index]);
    previewUrls[index] = null;
  }
  elements.score.textContent = '—';
  setStatus('Pronto', 'Carica due immagini per avviare il confronto.');
  updateButton();
});

window.addEventListener('pagehide', () => {
  for (const url of previewUrls) if (url) URL.revokeObjectURL(url);
});
