"""Speech projects: per-sentence generation, regeneration and merging into one WAV."""

import random
from datetime import datetime
from pathlib import Path
from typing import Callable

import soundfile as sf

from . import audio as au
from . import profiles, storage, training
from .text_split import split_sentences


def _path(name: str) -> Path:
    return storage.project_dir(name) / "project.json"


def list_projects() -> list[str]:
    return [n for n in storage.list_names("projects") if (storage.project_dir(n) / "project.json").is_file()]


def load_project(name: str) -> dict:
    p = storage.read_json(_path(name))
    if p is None:
        raise ValueError(f"Proyek '{name}' tidak ditemukan.")
    p.setdefault("lora", False)  # projects made before Tahap 2
    p.setdefault("checkpoint", None)
    return p


def _guard_training() -> None:
    if training.active_run():
        raise ValueError(training.BUSY)


def _lora_path(p: dict) -> Path | None:
    if not p["lora"]:
        return None
    if not p["checkpoint"]:
        raise ValueError("Belum ada checkpoint LoRA untuk profil ini — latih dulu di langkah 2, atau matikan LoRA.")
    return training.checkpoint_path(p["profile"], p["checkpoint"])


def _save(p: dict) -> None:
    storage.write_json(_path(p["name"]), p)


def create_project(name: str, profile: str, text: str) -> dict:
    folder = storage.project_dir(name)
    if folder.exists():
        raise ValueError(f"Proyek '{folder.name}' sudah ada.")
    profiles.get_info(profile)
    ckpts = training.checkpoints(profile)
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
        "lora": bool(ckpts),  # spec §5.5: LoRA on by default once the profile has a checkpoint
        "checkpoint": ckpts[0] if ckpts else None,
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


def _norm(text: str) -> str:
    return " ".join((text or "").split())


def update_settings(name: str, *, cfg: float | None = None, steps: int | None = None,
                    lora: bool | None = None, checkpoint: str | None = None) -> dict:
    """Changing the LoRA settings does not reset sentence statuses: the user decides what to regenerate."""
    with storage.LOCK:
        return _update_settings(name, cfg, steps, lora, checkpoint)


def _update_settings(name: str, cfg, steps, lora=None, checkpoint=None) -> dict:
    p = load_project(name)
    if cfg is not None:
        p["cfg"] = float(cfg)
    if steps is not None:
        p["steps"] = int(steps)
    if lora is not None:
        p["lora"] = bool(lora)
    if checkpoint is not None:
        p["checkpoint"] = checkpoint or None
    _save(p)
    return p


def set_profile(name: str, profile: str) -> dict:
    """Switch the project's voice. Sentences already made with the old voice go back to "belum"
    (their audio is another speaker); LoRA follows the new profile's newest checkpoint."""
    with storage.LOCK:
        p = load_project(name)
        if profile == p["profile"]:
            return p
        profiles.get_info(profile)  # raises for an unknown profile
        ckpts = training.checkpoints(profile)
        p.update(profile=profile, lora=bool(ckpts), checkpoint=ckpts[0] if ckpts else None)
        for s in p["sentences"]:
            s["status"] = "pending"
        _save(p)
        return p


def update_sentence(name: str, idx: int, *, text: str | None = None, ok: bool | None = None) -> dict:
    with storage.LOCK:
        return _update_sentence(name, idx, text, ok)


def _update_sentence(name: str, idx: int, text: str | None, ok: bool | None) -> dict:
    p = load_project(name)
    s = _sentence(p, idx)
    if text is not None and _norm(text) != s["text"]:
        if not _norm(text):
            raise ValueError("Teks kalimat tidak boleh kosong.")
        s["text"] = _norm(text)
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
    _guard_training()
    p = load_project(name)
    s = _sentence(p, idx)
    lora_path = _lora_path(p)
    ref_wav, ref_text = profiles.get_reference(p["profile"])
    seed = random.randint(0, 2**31 - 1) if new_seed or s["seed"] is None else s["seed"]
    while new_seed and seed == s["seed"]:
        seed = random.randint(0, 2**31 - 1)
    text = s["text"]
    wav, sr = engine.synthesize(text, ref_wav, ref_text, seed=seed, cfg=p["cfg"], steps=p["steps"],
                                 lora_path=lora_path)
    rel = f"sentences/{s['idx']:04d}.wav"
    au.write_wav(storage.project_dir(name) / rel, wav, sr)
    with storage.LOCK:  # re-read so edits made while generating are not lost
        p = load_project(name)
        s = _sentence(p, idx)
        if s["text"] == text:
            s.update(seed=seed, file=rel, status="generated")
        else:  # text changed mid-generation: this audio no longer matches it
            s.update(file=rel, status="pending")
        _save(p)
    return s


def generate_missing(name: str, engine, on_progress: Callable[[int, int], None]) -> int:
    _guard_training()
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
    with storage.LOCK:
        p = load_project(name)
        p["pause_s"] = float(pause_s)
        _save(p)
    return out, sum(1 for s in p["sentences"] if s["status"] != "ok")
