# Applicazioni immagini AI

La web app offre sei strumenti separati, elaborati nel browser:

- **img2txt**: classificazione ImageNet, descrizione Florence-2 e controlli NSFW con Transformers.js/ONNX Runtime.
- **img2img**: super-risoluzione Swin2SR e generazione da prompt Janus Pro.
- **FLUX.2**: generazione e modifica immagini con FLUX.2 Klein via WebGPU.
- **Hand tracking**: rilevamento webcam e landmarks della mano con il modello Hand Pose di TensorFlow.js.
- **Face match**: confronto locale fra due immagini con YuNet e il modello SFace OpenCV.

Ogni applicazione ha la propria cartella (`img2txt/`, `img2img/`, `flux2/`, `handtrack/`, `face-recognition/`). I moduli comuni per stile, metriche runtime e cache modelli restano nella directory `web/`.

## Avvio locale

Dalla cartella principale del progetto:

```bash
bun run web
```

Apri <http://127.0.0.1:8080>. Per cambiare porta: `PORT=3000 bun run web`. Per i modelli Hugging Face e le librerie CDN serve una connessione Internet al primo utilizzo. Hand tracking richiede il permesso webcam e un’origine sicura (HTTPS o localhost).

I modelli Transformers.js vengono memorizzati nell’Origin Private File System (OPFS) del browser e riutilizzati nelle visite successive. Lo spazio disponibile dipende dalla quota del browser; in caso di mancato supporto il runtime può usare la cache standard.

## Deploy Docker

Per pubblicare il codice su Git esegui `./publish.sh`. Per costruire e pubblicare l’immagine Docker esegui `./deploy.sh [tag]` (predefinita `docker.io/andpra70/img2txt:latest`). Per aggiornare il servizio sul server di produzione esegui `./deploy-onserver.sh`. Il front controller espone l’indice su `/img2txt/`; le applicazioni sono disponibili sotto `/img2txt/img2txt/`, `/img2txt/img2img/`, `/img2txt/flux2/`, `/img2txt/handtrack/` e `/img2txt/face-recognition/`. In locale, `docker compose up --build -d` avvia il sito sulla porta 8080.

Il server web e Nginx impostano `Cross-Origin-Opener-Policy: same-origin` e `Cross-Origin-Embedder-Policy: require-corp` per `crossOriginIsolated` e i thread WASM. FLUX elabora il prompt con il text encoder prima di inizializzare il transformer e rilascia la relativa sessione; il runtime rilascia il device WebGPU dopo le fasi pesanti per contenere la VRAM. La misura VRAM visibile è una stima parziale, perché il browser non espone l’allocazione effettiva del dispositivo.

## Strumenti

Apri `/img2txt/` per analizzare immagini. Florence-2 genera una descrizione dettagliata; la classificazione generale mostra le classi ImageNet. Il rilevamento di contenuti adulti combina un modello binario e uno a cinque classi, con risultati probabilistici.

Apri `/img2img/` per aumentare la risoluzione 2× con `Xenova/swin2SR-lightweight-x2-64` o generare immagini da prompt con `onnx-community/Janus-Pro-1B-ONNX`. I modelli operano localmente nel browser.

Apri `/flux2/` per FLUX.2 Klein 4B, basato sullo [Space ufficiale](https://huggingface.co/spaces/ryanhlewis/flux2-webgpu). Accetta un prompt e un’immagine facoltativa; gli asset custom low-bit vengono scaricati da Hugging Face. Consulta la licenza del modello prima dell’uso.

Apri `/handtrack/` e avvia la webcam per rilevare le mani e i punti articolari in tempo reale. Il video resta sul dispositivo. La pagina si ispira alla [demo TensorFlow.js](https://storage.googleapis.com/tfjs-models/demos/handtrack/index.html) e carica TensorFlow.js e il modello Hand Pose da unpkg.

Apri `/face-recognition/` per confrontare due volti. Il port carica OpenCV.js, YuNet per la rilevazione e SFace per il descrittore; i due modelli ONNX sono scaricati da Hugging Face e memorizzati in OPFS. Il punteggio e la soglia sono indicativi: la somiglianza non prova l’identità.
