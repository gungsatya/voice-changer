import sys
from pathlib import Path

import os

import pytest

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    monkeypatch.setenv("BALIVOICE_ROOT", str(tmp_path / "BaliVoice"))
    return tmp_path / "BaliVoice"
