#!/usr/bin/env bash
# Idempotent setup for Google Colab. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v ffmpeg >/dev/null; then
  apt-get update -qq && apt-get install -y -qq ffmpeg
fi
if ! ldconfig -p | grep -q libsndfile; then
  apt-get update -qq && apt-get install -y -qq libsndfile1
fi

echo ">> Memasang dependensi aplikasi (VoxCPM2, Gradio, Silero VAD)…"
pip install -q -r requirements.txt
pip install -q uv

# Omnilingual ASR lives in its own virtualenv so its PyTorch/fairseq2 pins cannot clash with VoxCPM.
if [ ! -x /content/asr-env/bin/python ]; then
  echo ">> Membuat lingkungan ASR terpisah (/content/asr-env)…"
  uv venv /content/asr-env --python 3.12
  uv pip install --python /content/asr-env/bin/python omnilingual-asr
fi
/content/asr-env/bin/python -c "import omnilingual_asr" && echo ">> Lingkungan ASR siap."
echo ">> Instalasi selesai."
