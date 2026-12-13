"""Data root on Google Drive, name validation and atomic JSON files."""

import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Literal

DEFAULT_ROOT = "/content/drive/MyDrive/BaliVoice"
# Serializes read-modify-write of profile/project JSON between concurrent Gradio handlers.
LOCK = threading.RLock()
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")


def root() -> Path:
    return Path(os.environ.get("BALIVOICE_ROOT", DEFAULT_ROOT))


def _checked(name: str, what: str) -> str:
    name = (name or "").strip()
    if not NAME_RE.match(name):
        raise ValueError(
            f"Nama {what} harus 2–64 karakter: huruf, angka, '_' atau '-', diawali huruf/angka "
            "(contoh: Bli_Made_Denpasar)."
        )
    return name


def profile_dir(name: str) -> Path:
    return root() / "profiles" / _checked(name, "profil")


def project_dir(name: str) -> Path:
    return root() / "projects" / _checked(name, "proyek")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def list_names(kind: Literal["profiles", "projects"]) -> list[str]:
    base = root() / kind
    if not base.is_dir():
        return []
    return sorted((p.name for p in base.iterdir() if p.is_dir() and NAME_RE.match(p.name)), key=str.lower)
