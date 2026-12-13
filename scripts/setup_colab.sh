#!/usr/bin/env bash
# Idempotent setup for Google Colab. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v ffmpeg >/dev/null; then
  apt-get update -qq && apt-get install -y -qq ffmpeg
fi
if ! (ldconfig -p | grep libsndfile >/dev/null); then
  apt-get update -qq && apt-get install -y -qq libsndfile1
fi

echo ">> Memasang dependensi aplikasi (VoxCPM2, Gradio, Silero VAD)…"
pip install -q -r requirements.txt
pip install -q uv

# Omnilingual ASR lives in its own virtualenv so its PyTorch/fairseq2 pins cannot clash with VoxCPM.
ASR_ENV="${ASR_ENV:-/content/asr-env}"
asr_ok() { [ -x "$ASR_ENV/bin/python" ] && "$ASR_ENV/bin/python" -c "import omnilingual_asr" 2>/dev/null; }
if ! asr_ok; then
  echo ">> Membuat lingkungan ASR terpisah ($ASR_ENV)…"
  rm -rf "$ASR_ENV"  # a half-finished install from an earlier run is rebuilt from scratch
  uv venv "$ASR_ENV" --python 3.12
  uv pip install --python "$ASR_ENV/bin/python" omnilingual-asr
fi
asr_ok && echo ">> Lingkungan ASR siap."
echo ">> Instalasi selesai."
