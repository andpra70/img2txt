#!/usr/bin/env bash
set -Eeuo pipefail

ENV_NAME="${IMG2TXT_CONDA_ENV:-img2txt-cuda}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

die() {
  printf 'Errore: %s\n' "$*" >&2
  exit 1
}

command -v conda >/dev/null 2>&1 || die "conda non trovato nel PATH. Installa Miniconda/Anaconda o attiva il suo ambiente shell."
command -v bun >/dev/null 2>&1 || die "bun non trovato nel PATH."

# Attiva Conda anche quando lo script è eseguito da una shell che non ha
# caricato conda.sh (per esempio con ./scripts/avvia-gpu.sh).
CONDA_BASE="$(conda info --base 2>/dev/null)" || die "impossibile individuare l'installazione Conda."
CONDA_SH="$CONDA_BASE/etc/profile.d/conda.sh"
[[ -r "$CONDA_SH" ]] || die "script di attivazione Conda non trovato: $CONDA_SH"
# shellcheck source=/dev/null
source "$CONDA_SH"

if ! conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -Fxq "$ENV_NAME"; then
  printf 'Creo l’ambiente Conda %s con cuDNN 9 e il runtime CUDA 12...\n' "$ENV_NAME"
  conda create -y -n "$ENV_NAME" -c conda-forge cudnn=9 cuda-version=12 || die "creazione dell'ambiente Conda fallita."
else
  printf 'Uso l’ambiente Conda esistente: %s\n' "$ENV_NAME"
fi

# Se l'ambiente esisteva già ma non conteneva cuDNN, installa comunque le
# dipendenze richieste da ONNX Runtime. Conda non reinstalla i pacchetti già presenti.
conda install -y -n "$ENV_NAME" -c conda-forge cudnn=9 cuda-version=12 || die "installazione di cuDNN 9/CUDA 12 nell'ambiente Conda fallita."

conda activate "$ENV_NAME" || die "attivazione dell'ambiente Conda fallita."
[[ -d "$CONDA_PREFIX/lib" ]] || die "directory librerie Conda non trovata: $CONDA_PREFIX/lib"

# ONNX Runtime carica le librerie native con dlopen; includiamo i .so
# dell'ambiente attivo nella ricerca del loader dinamico.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if ! compgen -G "$CONDA_PREFIX/lib/libcudnn.so.9*" >/dev/null; then
  die "libcudnn.so.9 non trovata in $CONDA_PREFIX/lib. Prova a ricreare l'ambiente o verifica il canale conda-forge."
fi

cd "$SCRIPT_DIR"
exec bun run start -- "$@"
