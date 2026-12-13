"""Draft Balinese transcripts via Omnilingual ASR, run in its own virtualenv as a subprocess."""

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

DEFAULT_PYTHON = "/content/asr-env/bin/python"
DEFAULT_MODEL = "omniASR_LLM_1B_v2"
LANG = "ban_Latn"


def transcribe(files: list[Path], on_progress: Callable[[int, int], None]) -> list[str]:
    py = os.environ.get("BALIVOICE_ASR_PYTHON", DEFAULT_PYTHON)
    worker = os.environ.get("BALIVOICE_ASR_WORKER", str(Path(__file__).with_name("asr_worker.py")))
    if not Path(py).is_file():
        raise RuntimeError(
            f"Lingkungan ASR tidak ditemukan ({py}). Jalankan ulang sel instalasi di notebook."
        )
    with tempfile.TemporaryDirectory() as tmp:
        job, out = Path(tmp) / "job.json", Path(tmp) / "out.json"
        job.write_text(json.dumps({
            "files": [str(f) for f in files],
            "lang": LANG,
            "model_card": os.environ.get("BALIVOICE_ASR_MODEL", DEFAULT_MODEL),
            "batch_size": 4,
        }), encoding="utf-8")
        proc = subprocess.Popen([py, worker, str(job), str(out)], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        last_error, tail = "", []
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("PROGRESS "):
                done, total = line.split()[1:3]
                on_progress(int(done), int(total))
            elif line.startswith("ERROR "):
                last_error = line[6:]
            elif line:
                tail = (tail + [line])[-5:]
        code = proc.wait()
        if code != 0 or not out.is_file():
            raise RuntimeError(f"Transkripsi gagal: {last_error or ' | '.join(tail) or f'kode {code}'}")
        texts = json.loads(out.read_text(encoding="utf-8"))["texts"]
    if len(texts) != len(files):
        raise RuntimeError("Transkripsi gagal: jumlah hasil tidak sama dengan jumlah segmen.")
    return texts
