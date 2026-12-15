# img2txt nel browser

La pagina analizza un’immagine caricata dall’utente direttamente nel browser con Transformers.js e ONNX Runtime. Florence-2 (`onnx-community/Florence-2-base-ft`) genera una descrizione dettagliata con `<MORE_DETAILED_CAPTION>`: usa WebGPU con quantizzazione mista quando disponibile e WASM q8 altrimenti. La classificazione generale mostra anche le classi ImageNet. Per contenuti adulti combina un rilevatore binario (`onnx-community/nsfw_image_detection-ONNX`) e un classificatore a cinque classi (`onnx-community/nsfw-classifier-ONNX`: `drawings`, `hentai`, `neutral`, `porn`, `sexy`); i risultati sono mostrati separatamente, con punteggi non equivalenti a una certezza. I modelli vengono scaricati al primo avvio e poi salvati nella cache del browser; l’immagine selezionata resta locale.

## Avvio locale

Dalla cartella principale del progetto:

```bash
bun run web
```

Apri <http://127.0.0.1:8080>. Per cambiare porta: `PORT=3000 bun run web`, poi apri <http://127.0.0.1:3000>. Usa un browser recente con WebGPU abilitato per l’accelerazione GPU. Per caricare la libreria dal CDN e il modello da Hugging Face serve una connessione Internet al primo avvio.

## Deploy Docker

Per pubblicare il codice su Git esegui `./publish.sh`. Per costruire e pubblicare l’immagine Docker esegui `./deploy.sh [tag]` (predefinita `docker.io/andpra70/img2txt:latest`). Per aggiornare il servizio sul server di produzione esegui `./deploy-onserver.sh`; puoi configurare `DEPLOY_HOST` e `REMOTE_FRONT_CONTROLLER` come nelle app sorelle. Il front controller espone l’app su `/img2txt/`. In locale, `docker compose up --build -d` avvia il sito sulla porta 8080 (personalizzabile con `PORT`).

La navbar indica il backend selezionato e, quando Chrome espone `performance.memory`, una stima dell’heap JavaScript aggiunto dopo il caricamento del classificatore. La misura non include memoria GPU e non rappresenta il totale esatto della RAM occupata dai modelli.

La descrizione dettagliata è generata automaticamente e può essere imprecisa o omettere dettagli. Il rilevamento NSFW è probabilistico e può confondere nudità, pornografia, illustrazioni e contenuti non adulti. La soglia di evidenza mostrata è 50%; prova con un insieme rappresentativo di immagini e non considerare il risultato una verifica certa. Per le immagini NSFW l’interfaccia aggiunge una nota prudenziale e la descrizione resta visiva e non grafica.
