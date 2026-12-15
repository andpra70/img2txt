# Catalogo immagini con Bun e ONNX

CLI locale che attraversa una cartella e le sottocartelle, classifica ogni immagine con un modello ViT, estrae cinque etichette candidate e genera una breve descrizione. Scrive progressivamente i risultati in un CSV. Bun gestisce le dipendenze; Node.js esegue l'inferenza CUDA nativa per evitare il crash del binding ONNX con Bun 1.1.x.

## Requisiti

- Bun e Node.js installati.
- Per CUDA: GPU NVIDIA e driver/runtime CUDA compatibili con il provider CUDA di ONNX Runtime. La disponibilità dipende dalla piattaforma e dalla build nativa di ONNX Runtime.
- Connessione Internet al primo avvio per scaricare i modelli; poi vengono riutilizzati dalla cache.

## Installazione ed esecuzione

```bash
bun install
bun run start -- --input ./le_mie_foto --output ./catalogo.csv
```

Il progetto autorizza lo script di installazione di `onnxruntime-node` tramite `trustedDependencies`, ma Bun può saltare il suo `postinstall` quando il pacchetto è già installato. In quel caso scarica esplicitamente il provider CUDA:

```bash
bun run install:cuda
```

Lo script usa il rilevamento di CUDA di ONNX Runtime (su Linux x64 assume CUDA 12 se `nvcc` non è disponibile) e scarica i binari corrispondenti. Serve una connessione Internet. Poi rilancia `bun run start ...`.

Per CUDA usa `bun run start` oppure `./scripts/avvia-gpu.sh`: entrambi eseguono l'app con Node.js. Evita `bun run src/index.js` con Bun 1.1.x, che può terminare con un crash nativo durante l'inferenza.

## Avvio GPU con Conda

Lo script `scripts/avvia-gpu.sh` crea o riutilizza l'ambiente Conda `img2txt-cuda`, installa cuDNN 9 e il runtime CUDA 12, imposta il percorso delle librerie e avvia l'app. Puoi passare gli stessi argomenti della CLI:

```bash
./scripts/avvia-gpu.sh --input ~/Desktop/stampare/hard/ --output ./catalogo.csv
```

Per usare un altro nome di ambiente Conda, imposta `IMG2TXT_CONDA_ENV` prima di invocarlo.

## Versione web

Per provare l’interfaccia browser, consulta [web/README.md](web/README.md). La pagina consente di caricare un’immagine e classificarla localmente con WebGPU o WASM.

Avvia il server HTTP integrato in Bun dalla cartella principale:

```bash
bun run web
```

Apri <http://127.0.0.1:8080>. Per cambiare porta: `PORT=3000 bun run web`.

La CLI esplora anche le sottocartelle. I parametri predefiniti sono `./le_mie_foto` e `./catalogo.csv`.

Il profilo predefinito usa CUDA: classificatore `fp16` e captioner `fp32`. Il decoder FP16 pubblicato per il captioner viene rifiutato come modello non valido da ONNX Runtime 1.21; il captioner resta quindi in FP32, mentre la classificazione usa la GPU in FP16. Su CPU il profilo predefinito è `q8`:

```bash
bun run start -- --device cpu --dtype q8
```

Le varianti quantizzate `q8`/`q4` riducono memoria e dimensioni, ma non sono generalmente compatibili con il provider CUDA di ONNX Runtime. La disponibilità dei formati dipende dai file ONNX pubblicati per ogni modello. Se il backend CUDA non è disponibile, controlla la compatibilità CUDA/cuDNN della build di ONNX Runtime oppure seleziona CPU.

## CSV

Le colonne sono `File`, `Classe`, `Confidenza`, `Tag` e `Descrizione`. Classe e confidenza sono la previsione più probabile; i tag contengono le prime cinque classi ordinate per punteggio. Il classificatore usa le categorie ImageNet, non categorie personalizzate.
# img2txt
