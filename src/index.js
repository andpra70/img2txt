import fs from 'node:fs/promises';
import path from 'node:path';
import { pipeline } from '@huggingface/transformers';

const ESTENSIONI_VALIDE = new Set(['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif']);
const MODELLI = {
  caption: 'Xenova/vit-gpt2-image-captioning',
  classifier: 'Xenova/vit-base-patch16-224',
};

function usage() {
  console.log(`
Uso:
  bun run start -- [opzioni]

Opzioni:
  -i, --input <cartella>   Cartella immagini (default: ./le_mie_foto)
  -o, --output <file>      CSV di output (default: ./catalogo.csv)
  --device <cuda|cpu>      Dispositivo ONNX (default: cuda)
  --dtype <fp16|fp32|q8>   Precisione (default: fp16 su CUDA, q8 su CPU)
  -h, --help               Mostra questo aiuto

Esempi:
  bun run start -- --input ./foto --output ./catalogo.csv
  bun run start -- --device cpu --dtype q8
`);
}

function parseArgs(args) {
  const options = { input: './le_mie_foto', output: './catalogo.csv', device: 'cuda', dtype: undefined };
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    if (arg === '--help' || arg === '-h') { usage(); process.exit(0); }
    if (arg === '--input' || arg === '-i') options.input = args[++i];
    else if (arg === '--output' || arg === '-o') options.output = args[++i];
    else if (arg === '--device') options.device = args[++i];
    else if (arg === '--dtype') options.dtype = args[++i];
    else throw new Error(`Opzione sconosciuta: ${arg}`);
  }
  if (!options.input || !options.output) throw new Error('Input e output non possono essere vuoti.');
  if (!['cuda', 'cpu'].includes(options.device)) throw new Error('--device deve essere cuda o cpu.');
  options.dtype ??= options.device === 'cuda' ? 'fp16' : 'q8';
  if (!['fp16', 'fp32', 'q8'].includes(options.dtype)) throw new Error('--dtype deve essere fp16, fp32 o q8.');
  if (options.device === 'cuda' && options.dtype === 'q8') {
    throw new Error('ONNX Runtime CUDA non supporta in generale i modelli q8. Usa --dtype fp16 o fp32; q8 è disponibile con --device cpu.');
  }
  options.input = path.resolve(options.input);
  options.output = path.resolve(options.output);
  return options;
}

async function trovaImmagini(dir, lista = []) {
  const elementi = await fs.readdir(dir, { withFileTypes: true });
  for (const elemento of elementi) {
    const percorso = path.join(dir, elemento.name);
    if (elemento.isDirectory()) await trovaImmagini(percorso, lista);
    else if (elemento.isFile() && ESTENSIONI_VALIDE.has(path.extname(elemento.name).toLowerCase())) lista.push(percorso);
  }
  return lista;
}

const csvCell = (value) => `"${String(value ?? '').replaceAll('"', '""')}"`;
const errorText = (error) => error instanceof Error ? error.message : String(error);

async function avviaTagger() {
  const options = parseArgs(process.argv.slice(2));
  let immagini;
  try {
    immagini = (await trovaImmagini(options.input)).sort((a, b) => a.localeCompare(b));
  } catch (error) {
    throw new Error(`Non riesco a leggere "${options.input}": ${errorText(error)}`);
  }
  if (immagini.length === 0) { console.log(`Nessuna immagine trovata in ${options.input}`); return; }

  console.log(`Trovate ${immagini.length} immagini.`);
  const classifierOptions = { device: options.device, dtype: options.dtype };
  // Il decoder FP16 pubblicato per il captioner viene rifiutato da ORT 1.21
  // come grafo non valido; lasciamo il captioner in FP32 e la classificazione in FP16.
  const captionOptions = {
    device: options.device,
    dtype: options.device === 'cuda' ? 'fp32' : options.dtype,
  };
  const profilo = options.device === 'cuda'
    ? 'CUDA: classificatore fp16, captioner fp32'
    : `CPU: ${options.dtype}`;
  console.log(`Caricamento modelli ONNX (${profilo}); al primo avvio saranno scaricati e messi in cache...`);
  let captioner;
  let classifier;
  try {
    captioner = await pipeline('image-to-text', MODELLI.caption, captionOptions);
    classifier = await pipeline('image-classification', MODELLI.classifier, classifierOptions);
  } catch (error) {
    const message = errorText(error);
    if (message.includes('Subgraph output (logits) is an outer scope value')) {
      throw new Error(
        'Il decoder ONNX del captioner non è valido per questa versione di ONNX Runtime. Aggiorna il progetto e riprova: il captioner ora usa fp32 su CUDA, mentre il classificatore resta fp16. ' +
        `Dettaglio: ${message}`,
      );
    }
    if (options.device === 'cuda' && message.includes('libonnxruntime_providers_cuda.so')) {
      if (message.includes('libcudnn.so.9')) {
        throw new Error(
          'cuDNN 9 non è visibile al loader di sistema. Avvia il programma con `./scripts/avvia-gpu.sh --input <cartella> --output <file.csv>`: lo script installa cuDNN nell’ambiente Conda e imposta LD_LIBRARY_PATH. ' +
          `Dettaglio: ${message}`,
        );
      }
      throw new Error(
        'Provider CUDA di ONNX Runtime assente o non caricabile. Esegui `bun run install:cuda` per scaricare i binari CUDA di ONNX Runtime, poi avvia con `./scripts/avvia-gpu.sh`. ' +
        'Se il download CUDA fallisce o le librerie CUDA/cuDNN richieste non sono installate, verifica la compatibilità del toolkit oppure avvia con `--device cpu --dtype q8`. ' +
        `Dettaglio: ${message}`,
      );
    }
    throw error;
  }

  await fs.mkdir(path.dirname(options.output), { recursive: true });
  await fs.writeFile(options.output, 'File,Classe,Confidenza,Tag,Descrizione\n', 'utf8');
  let completate = 0;
  let fallite = 0;
  for (const imgPath of immagini) {
    try {
      const [classi, descrizioni] = await Promise.all([
        classifier(imgPath, { top_k: 5 }),
        captioner(imgPath, { max_new_tokens: 30 }),
      ]);
      const top = classi[0];
      const tags = classi.map((risultato) => risultato.label).join('; ');
      const descrizione = descrizioni[0]?.generated_text?.trim() ?? '';
      const row = [imgPath, top?.label ?? '', top?.score ?? '', tags, descrizione].map(csvCell).join(',') + '\n';
      await fs.appendFile(options.output, row, 'utf8');
      completate += 1;
      console.log(`✔ ${path.basename(imgPath)} -> ${top?.label ?? 'senza classe'} | ${descrizione}`);
    } catch (error) {
      fallite += 1;
      console.error(`✖ Errore su ${imgPath}: ${errorText(error)}`);
    }
  }
  console.log(`\nFinito: ${completate} completate, ${fallite} con errori. CSV: ${options.output}`);
}

avviaTagger().catch((error) => {
  console.error(`Errore: ${errorText(error)}`);
  process.exitCode = 1;
});
