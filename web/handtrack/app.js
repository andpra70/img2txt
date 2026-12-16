import { installRuntimeMetrics } from '../runtime-metrics.js';

installRuntimeMetrics();

const video = document.querySelector('#camera');
const canvas = document.querySelector('#overlay');
const context = canvas.getContext('2d');
const startButton = document.querySelector('#start');
const stopButton = document.querySelector('#stop');
const placeholder = document.querySelector('#placeholder');
const statusLabel = document.querySelector('#status');
const detail = document.querySelector('#detail');
const count = document.querySelector('#count');
const log = document.querySelector('#log');

let modelPromise;
let stream;
let running = false;
let framePending = false;

function report(message, error) {
  const line = `${new Date().toLocaleTimeString()} · ${message}${error ? ` · ${error.message || error}` : ''}`;
  log.textContent = `${line}\n${log.textContent}`.slice(0, 1800);
  if (error) console.error('[handtrack]', message, error);
  else console.info('[handtrack]', message);
}

function getModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      if (!globalThis.handpose?.load) throw new Error('Libreria TensorFlow Handpose non caricata. Verifica la connessione e i blocchi del CDN, poi ricarica la pagina.');
      if (globalThis.tf?.ready) await globalThis.tf.ready();
      const model = await globalThis.handpose.load();
      report(`Modello pronto · backend ${globalThis.tf?.getBackend?.() || 'TensorFlow.js'}`);
      return model;
    })().catch((error) => {
      modelPromise = null;
      throw error;
    });
  }
  return modelPromise;
}

function setRunning(value) {
  running = value;
  startButton.disabled = value;
  stopButton.disabled = !value;
  statusLabel.textContent = value ? 'Rilevamento attivo' : 'Pronto';
}

async function detectFrame(model) {
  if (!running || framePending || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
  framePending = true;
  try {
    const predictions = await model.estimateHands(video, false);
    if (!running) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    context.clearRect(0, 0, canvas.width, canvas.height);
    const fingers = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20], [5, 9, 13, 17]];
    for (const hand of predictions) {
      const points = hand.landmarks;
      context.lineWidth = Math.max(2, canvas.width / 360);
      context.strokeStyle = '#c5f36c';
      context.fillStyle = '#f1f6e8';
      for (const chain of fingers) {
        context.beginPath();
        chain.forEach((pointIndex, index) => {
          const [x, y] = points[pointIndex];
          if (index === 0) context.moveTo(x, y);
          else context.lineTo(x, y);
        });
        context.stroke();
      }
      for (const [x, y] of points) {
        context.beginPath();
        context.arc(x, y, Math.max(2.5, canvas.width / 240), 0, Math.PI * 2);
        context.fill();
      }
    }
    count.textContent = String(predictions.length);
    detail.textContent = `${predictions.length ? predictions[0].landmarks.length : 21} punti articolari per mano · ${globalThis.tf?.getBackend?.() || 'runtime locale'}`;
  } catch (error) {
    report('Errore durante l’inferenza', error);
    detail.textContent = error.message || String(error);
    stopCamera();
  } finally {
    framePending = false;
    if (running) requestAnimationFrame(() => detectFrame(model));
  }
}

function stopCamera() {
  running = false;
  for (const track of stream?.getTracks() || []) track.stop();
  stream = null;
  video.srcObject = null;
  video.hidden = true;
  canvas.hidden = true;
  placeholder.hidden = false;
  context.clearRect(0, 0, canvas.width, canvas.height);
  count.textContent = '0';
  setRunning(false);
  report('Fotocamera e rilevamento fermati');
}

async function startCamera() {
  startButton.disabled = true;
  statusLabel.textContent = 'Caricamento…';
  detail.textContent = 'Richiedo accesso alla fotocamera e preparo il modello.';
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('La webcam richiede HTTPS o localhost e un browser con supporto getUserMedia.');
    const model = await getModel();
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: 'user', width: { ideal: 960 }, height: { ideal: 720 } } });
    video.srcObject = stream;
    await video.play();
    placeholder.hidden = true;
    video.hidden = false;
    canvas.hidden = false;
    setRunning(true);
    report(`Webcam attiva · ${video.videoWidth}×${video.videoHeight}`);
    detectFrame(model);
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    stream = null;
    statusLabel.textContent = 'Avvio non riuscito';
    detail.textContent = error.message || String(error);
    report('Impossibile avviare il rilevamento', error);
    startButton.disabled = false;
  }
}

startButton.addEventListener('click', startCamera);
stopButton.addEventListener('click', stopCamera);
window.addEventListener('pagehide', () => {
  running = false;
  stream?.getTracks().forEach((track) => track.stop());
  modelPromise?.then((model) => model.dispose()).catch(() => {});
});
