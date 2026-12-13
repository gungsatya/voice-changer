"""Speech projects: per-sentence generation, regeneration and merging into one WAV."""

import random
from datetime import datetime
from pathlib import Path
from typing import Callable

import soundfile as sf

from . import audio as au
from . import profiles, storage
from .text_split import split_sentences


def _path(name: str) -> Path:
    return storage.project_dir(name) / "project.json"


def list_projects() -> list[str]:
    return [n for n in storage.list_names("projects") if (storage.project_dir(n) / "project.json").is_file()]


def load_project(name: str) -> dict:
    p = storage.read_json(_path(name))
    if p is None:
        raise ValueError(f"Proyek '{name}' tidak ditemukan.")
    return p


def _save(p: dict) -> None:
    storage.write_json(_path(p["name"]), p)


def create_project(name: str, profile: str, text: str) -> dict:
    folder = storage.project_dir(name)
    if folder.exists():
        raise ValueError(f"Proyek '{folder.name}' sudah ada.")
    profiles.get_info(profile)
    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("Teks pidato masih kosong.")
    p = {
        "name": folder.name,
        "profile": profile,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "pause_s": 0.4,
        "cfg": 2.0,
        "steps": 10,
        "sentences": [{"idx": i, "text": t, "seed": None, "file": None, "status": "pending"}
                      for i, t in enumerate(sentences, 1)],
    }
    _save(p)
    return p


def _sentence(p: dict, idx: int) -> dict:
    s = next((s for s in p["sentences"] if s["idx"] == int(idx)), None)
    if s is None:
        raise ValueError(f"Kalimat {idx} tidak ditemukan.")
    return s


def update_settings(name: str, *, cfg: float | None = None, steps: int | None = None) -> dict:
    p = load_project(name)
    if cfg is not None:
        p["cfg"] = float(cfg)
    if steps is not None:
        p["steps"] = int(steps)
    _save(p)
    return p


def update_sentence(name: str, idx: int, *, text: str | None = None, ok: bool | None = None) -> dict:
    p = load_project(name)
    s = _sentence(p, idx)
    if text is not None and text.strip() != s["text"]:
        if not text.strip():
            raise ValueError("Teks kalimat tidak boleh kosong.")
        s["text"] = " ".join(text.split())
        s["status"] = "pending"
    if ok is not None:
        if ok and not (s["file"] and s["status"] != "pending"):
            raise ValueError(f"Kalimat {idx} belum di-generate.")
        if s["status"] != "pending":
            s["status"] = "ok" if ok else "generated"
    _save(p)
    return s


def sentence_path(name: str, s: dict) -> Path | None:
    return storage.project_dir(name) / s["file"] if s.get("file") else None


def generate_sentence(name: str, idx: int, engine, new_seed: bool = True) -> dict:
    p = load_project(name)
    s = _sentence(p, idx)
    ref_wav, ref_text = profiles.get_reference(p["profile"])
    seed = random.randint(0, 2**31 - 1) if new_seed or s["seed"] is None else s["seed"]
    while new_seed and seed == s["seed"]:
        seed = random.randint(0, 2**31 - 1)
    wav, sr = engine.synthesize(s["text"], ref_wav, ref_text, seed=seed, cfg=p["cfg"], steps=p["steps"])
    rel = f"sentences/{s['idx']:04d}.wav"
    au.write_wav(storage.project_dir(name) / rel, wav, sr)
    # re-read so edits made while generating (other sentences) are not lost
    p = load_project(name)
    s = _sentence(p, idx)
    s.update(seed=seed, file=rel, status="generated")
    _save(p)
    return s


def generate_missing(name: str, engine, on_progress: Callable[[int, int], None]) -> int:
    todo = [s["idx"] for s in load_project(name)["sentences"] if s["status"] == "pending"]
    for i, idx in enumerate(todo, 1):
        generate_sentence(name, idx, engine)
        on_progress(i, len(todo))
    return len(todo)


def merge(name: str, pause_s: float) -> tuple[Path, int]:
    p = load_project(name)
    missing = [s["idx"] for s in p["sentences"] if s["status"] == "pending" or not s["file"]]
    if missing:
        raise ValueError(f"Kalimat {', '.join(map(str, missing))} belum di-generate.")
    clips, sr = [], None
    for s in p["sentences"]:
        y, sr_i = sf.read(storage.project_dir(name) / s["file"], dtype="float32")
        if sr is not None and sr_i != sr:
            raise ValueError("Sample rate kalimat tidak sama; generate ulang kalimat yang bermasalah.")
        sr = sr_i
        clips.append(y)
    out = storage.project_dir(name) / "final.wav"
    au.write_wav(out, au.concat_with_pauses(clips, sr, pause_s=pause_s), sr)
    p["pause_s"] = float(pause_s)
    _save(p)
    return out, sum(1 for s in p["sentences"] if s["status"] != "ok")
