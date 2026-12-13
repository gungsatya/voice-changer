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
  # fairseq2n 0.6 pins torch==2.8.0, but torchaudio>=2.9 declares no torch pin, so the resolver would
  # pick an ABI-incompatible torchaudio ("undefined symbol: torch_library_impl"). Likewise fairseq2 0.6
  # pins numpy~=1.23 while pyarrow 26 needs NumPy>=2 at import. Verified: this set imports cleanly.
  uv pip install --python "$ASR_ENV/bin/python" "omnilingual-asr==0.2.0" "torch==2.8.0" "torchaudio==2.8.0" "pyarrow==25.0.0"
fi
if ! asr_ok; then
  echo ">> GAGAL: lingkungan ASR terpasang tetapi tidak bisa diimpor. Detail:"
  "$ASR_ENV/bin/python" -c "import omnilingual_asr" || true
  exit 1
fi
echo ">> Lingkungan ASR siap."
echo ">> Instalasi selesai."
