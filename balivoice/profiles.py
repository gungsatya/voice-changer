"""Voice profiles: source recording, segments with editable transcripts, reference clip."""

import shutil
from datetime import datetime
from pathlib import Path

from . import audio as au
from . import segmenter, storage

SOURCE_SR = 48000
REF_MIN, REF_MAX, REF_TARGET = 5.0, 15.0, 10.0


def _meta_path(name: str) -> Path:
    return storage.profile_dir(name) / "profile.json"


def _segs_path(name: str) -> Path:
    return storage.profile_dir(name) / "segments.json"


def list_profiles() -> list[str]:
    return [n for n in storage.list_names("profiles") if (storage.profile_dir(n) / "profile.json").is_file()]


def get_info(name: str) -> dict:
    meta = storage.read_json(_meta_path(name))
    if meta is None:
        raise ValueError(f"Profil '{name}' tidak ditemukan.")
    return meta


def _update_info(name: str, **changes) -> dict:
    with storage.LOCK:
        meta = get_info(name)
        meta.update(changes)
        storage.write_json(_meta_path(name), meta)
    return meta


def create_profile(name: str, upload_path: Path, notes: str = "") -> dict:
    folder = storage.profile_dir(name)
    if folder.exists():
        raise ValueError(f"Profil '{folder.name}' sudah ada.")
    if not upload_path or not Path(upload_path).is_file():
        raise ValueError("Unggah rekaman pidato terlebih dahulu.")
    y = au.load_audio(Path(upload_path), SOURCE_SR)  # raises ValueError before anything is written
    try:
        au.write_wav(folder / "source.wav", y, SOURCE_SR)
        meta = {
            "name": folder.name,
            "notes": (notes or "").strip(),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source_duration": round(len(y) / SOURCE_SR, 2),
            "reference_id": None,
            "stage": "created",
        }
        storage.write_json(folder / "profile.json", meta)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return meta


def run_segmentation(name: str, detect=None, force: bool = False) -> list[dict]:
    folder = storage.profile_dir(name)
    get_info(name)
    old = load_segments(name)
    if any(s["text"] for s in old):
        if not force:
            raise ValueError(
                "Profil ini sudah punya transkrip. Memotong ulang akan menghapus semua teks yang sudah "
                "dikoreksi — centang konfirmasi 'Potong ulang' bila memang ingin mengulang."
            )
        storage.write_json(folder / f"segments.backup-{datetime.now():%Y%m%d-%H%M%S}.json", old)
    raw = segmenter.segment_file(folder / "source.wav", folder / "segments", detect=detect)
    segs = [{**s, "asr_text": "", "text": "", "use": True} for s in raw]
    save_segments(name, segs)
    _update_info(name, stage="segmented", reference_id=None)
    return segs


def load_segments(name: str) -> list[dict]:
    return storage.read_json(_segs_path(name), default=[])


def save_segments(name: str, segs: list[dict]) -> None:
    storage.write_json(_segs_path(name), segs)


def segment_path(name: str, seg: dict) -> Path:
    return storage.profile_dir(name) / "segments" / seg["file"]


def update_segment(name: str, seg_id: int, *, text: str | None = None, use: bool | None = None) -> dict:
    with storage.LOCK:
        return _update_segment(name, seg_id, text=text, use=use)


def _update_segment(name: str, seg_id: int, *, text: str | None, use: bool | None) -> dict:
    segs = load_segments(name)
    seg = next((s for s in segs if s["id"] == int(seg_id)), None)
    if seg is None:
        raise ValueError(f"Segmen {seg_id} tidak ditemukan.")
    if text is not None:
        seg["text"] = text.strip()
    if use is not None:
        if use and not seg["text"]:
            raise ValueError(f"Segmen {seg_id} belum punya teks, jadi belum bisa dipakai.")
        seg["use"] = bool(use)
    if not seg["text"]:
        seg["use"] = False
    save_segments(name, segs)
    return seg


def apply_asr(name: str, texts: dict[int, str]) -> None:
    with storage.LOCK:
        _apply_asr(name, texts)


def _apply_asr(name: str, texts: dict[int, str]) -> None:
    segs = load_segments(name)
    for s in segs:
        if s["id"] not in texts:
            continue
        new = (texts[s["id"]] or "").strip()
        user_edited = s["text"] != s["asr_text"]
        s["asr_text"] = new
        if not user_edited:
            s["text"] = new
            s["use"] = bool(new)
    save_segments(name, segs)
    _update_info(name, stage="transcribed")


def used_duration(name: str) -> float:
    return sum(s["duration"] for s in load_segments(name) if s["use"] and s["text"])


def _eligible(s: dict) -> bool:
    return s["use"] and bool(s["text"]) and REF_MIN <= s["duration"] <= REF_MAX


def suggest_reference(name: str) -> int | None:
    cands = [s for s in load_segments(name) if _eligible(s)]
    if not cands:
        return None
    return min(cands, key=lambda s: abs(s["duration"] - REF_TARGET))["id"]


def set_reference(name: str, seg_id: int) -> None:
    seg = next((s for s in load_segments(name) if s["id"] == int(seg_id)), None)
    if seg is None:
        raise ValueError(f"Segmen {seg_id} tidak ditemukan.")
    if not (seg["use"] and seg["text"]):
        raise ValueError("Klip referensi harus segmen yang dipakai dan sudah punya teks.")
    _update_info(name, reference_id=seg["id"])


def get_reference(name: str) -> tuple[Path, str]:
    ref_id = get_info(name).get("reference_id")
    seg = next((s for s in load_segments(name) if s["id"] == ref_id), None)
    if seg is None or not (seg["use"] and seg["text"]):
        raise ValueError(
            "Klip referensi belum dipilih atau tidak lagi dipakai. Pilih di langkah 1 · Siapkan Data."
        )
    return segment_path(name, seg), seg["text"]
