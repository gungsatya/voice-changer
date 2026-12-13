"""Audio loading (any format via ffmpeg), writing, normalizing and joining."""

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio(path: Path, sr: int) -> np.ndarray:
    """Decode any audio file to float32 mono at `sr` using ffmpeg."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        msg = proc.stderr.decode(errors="replace").strip().splitlines()
        raise ValueError(f"Berkas audio tidak bisa dibaca: {msg[-1] if msg else Path(path).name}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(audio, dtype=np.float32), sr, subtype="PCM_16")


def peak_normalize(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    m = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if m < 1e-6:
        return audio.astype(np.float32)
    return (audio / m * peak).astype(np.float32)


def _fade(clip: np.ndarray, n: int) -> np.ndarray:
    clip = clip.astype(np.float32).copy()
    n = min(n, len(clip) // 2)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        clip[:n] *= ramp
        clip[-n:] *= ramp[::-1]
    return clip


def concat_with_pauses(clips: list[np.ndarray], sr: int, pause_s: float = 0.4, fade_ms: int = 10) -> np.ndarray:
    n_fade = int(sr * fade_ms / 1000)
    gap = np.zeros(int(round(pause_s * sr)), dtype=np.float32)
    parts: list[np.ndarray] = []
    for i, c in enumerate(clips):
        if i:
            parts.append(gap)
        parts.append(_fade(np.asarray(c), n_fade))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
