import sys
from pathlib import Path

import pytest

from balivoice import asr

FAKE = str(Path(__file__).with_name("fake_asr_worker.py"))


@pytest.fixture(autouse=True)
def fake_worker(monkeypatch):
    monkeypatch.setenv("BALIVOICE_ASR_PYTHON", sys.executable)
    monkeypatch.setenv("BALIVOICE_ASR_WORKER", FAKE)


def test_transcribe_with_fake_worker(tmp_path):
    files = [tmp_path / f"{i:04d}.wav" for i in range(1, 6)]
    seen = []
    texts = asr.transcribe(files, on_progress=lambda d, t: seen.append((d, t)))
    assert texts == [f"teks {f.name} ban_Latn" for f in files]
    assert [d for d, _ in seen] == sorted(d for d, _ in seen) and seen[-1] == (5, 5)


def test_transcribe_worker_error(tmp_path):
    with pytest.raises(RuntimeError, match="Transkripsi gagal: model gagal memuat"):
        asr.transcribe([tmp_path / "ok.wav", tmp_path / "bad.wav"], on_progress=lambda d, t: None)


def test_missing_asr_env(monkeypatch, tmp_path):
    monkeypatch.setenv("BALIVOICE_ASR_PYTHON", str(tmp_path / "nope" / "python"))
    with pytest.raises(RuntimeError, match="Lingkungan ASR"):
        asr.transcribe([tmp_path / "a.wav"], on_progress=lambda d, t: None)


def test_worker_parses_without_heavy_imports():
    import ast
    src = Path(asr.__file__).with_name("asr_worker.py").read_text()
    tree = ast.parse(src)
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert all(getattr(n, "module", None) != "omnilingual_asr.models.inference.pipeline" for n in top)
