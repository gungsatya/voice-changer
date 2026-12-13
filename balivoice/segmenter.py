"""Cut a long speech recording into 3–15 s training segments at pauses."""

import math
import shutil
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio as au

SR = 16000
PAD_S = 0.2  # silence kept around each segment
MAX_GAP_S = 1.0  # a longer pause always ends a segment
FOLD_GAP_S = 2.0  # a too-short piece may join a neighbour only across a pause up to this
Region = tuple[float, float]


def detect_speech(audio16k: np.ndarray) -> list[Region]:
    """Speech regions (seconds) found by Silero VAD."""
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    model = load_silero_vad()
    stamps = get_speech_timestamps(
        torch.from_numpy(audio16k), model, sampling_rate=SR, return_seconds=True, min_silence_duration_ms=250
    )
    return [(float(s["start"]), float(s["end"])) for s in stamps]


def split_long_regions(regions: list[Region], audio16k: np.ndarray, sr: int, max_s: float) -> list[Region]:
    """Recursively split regions longer than max_s at their quietest 20 ms frame (middle 60%)."""
    out: list[Region] = []
    frame = int(sr * 0.02)
    for s, e in regions:
        if e - s <= max_s:
            out.append((s, e))
            continue
        lo, hi = int((s + 0.2 * (e - s)) * sr), int((s + 0.8 * (e - s)) * sr)
        chunk = audio16k[lo:hi]
        n = len(chunk) // frame
        if n < 1:
            out.append((s, e))
            continue
        rms = np.sqrt(np.mean(chunk[: n * frame].reshape(n, frame) ** 2, axis=1))
        cut = (lo + (int(np.argmin(rms)) + 0.5) * frame) / sr
        out.extend(split_long_regions([(s, cut), (cut, e)], audio16k, sr, max_s))
    return out


def plan_segments(speech: list[Region], total_s: float, min_s: float = 3.0, max_s: float = 15.0) -> list[Region]:
    budget = max_s - 2 * PAD_S
    regions: list[Region] = []
    for s, e in sorted(speech):
        s, e = max(0.0, s), min(total_s, e)
        if e - s <= 0:
            continue
        n = math.ceil((e - s) / budget)  # equal split only for regions still too long
        step = (e - s) / n
        regions.extend((s + i * step, s + (i + 1) * step) for i in range(n))

    groups: list[list[float]] = []
    for s, e in regions:
        if groups and e - groups[-1][0] <= budget and s - groups[-1][1] <= MAX_GAP_S:
            groups[-1][1] = e
        else:
            groups.append([s, e])

    # Fold groups that are too short into a neighbour when it fits, else drop them.
    changed = True
    while changed:
        changed = False
        for i, (s, e) in enumerate(groups):
            if e - s + 2 * PAD_S >= min_s:
                continue
            if i > 0 and e - groups[i - 1][0] <= budget and s - groups[i - 1][1] <= FOLD_GAP_S:
                groups[i - 1][1] = e
            elif (i + 1 < len(groups) and groups[i + 1][1] - s <= budget
                  and groups[i + 1][0] - e <= FOLD_GAP_S):
                groups[i + 1][0] = s
            del groups[i]
            changed = True
            break

    out: list[Region] = []
    for i, (s, e) in enumerate(groups):
        before = s - (groups[i - 1][1] if i else 0.0)
        after = (groups[i + 1][0] if i + 1 < len(groups) else total_s) - e
        out.append((s - min(PAD_S, before / 2), e + min(PAD_S, after / 2)))
    return [(s, e) for s, e in out if e - s >= min_s - 1e-6]


def segment_file(src: Path, out_dir: Path, detect: Callable[[np.ndarray], list[Region]] | None = None) -> list[dict]:
    y = au.load_audio(src, SR)
    total = len(y) / SR
    speech = (detect or detect_speech)(y)
    speech = split_long_regions(speech, y, SR, 15.0 - 2 * PAD_S)
    plan = plan_segments(speech, total)
    if not plan:
        raise ValueError("Tidak ditemukan bagian suara yang cukup panjang dalam rekaman.")
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    segs = []
    for i, (s, e) in enumerate(plan, 1):
        clip = au.peak_normalize(y[int(s * SR): int(e * SR)])
        name = f"{i:04d}.wav"
        au.write_wav(out_dir / name, clip, SR)
        segs.append({"id": i, "file": name, "start": round(s, 3), "end": round(e, 3), "duration": round(len(clip) / SR, 3)})
    return segs
