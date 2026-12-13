"""Lazy-loaded VoxCPM2 wrapper (Tahap 1: zero-shot ultimate cloning)."""

import gc
import random
import threading
from pathlib import Path

import numpy as np

MODEL_ID = "openbmb/VoxCPM2"


def _torch():
    try:
        import torch
    except ImportError:  # tests run without torch
        return None
    return torch


class Engine:
    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            from voxcpm import VoxCPM

            self._model = VoxCPM.from_pretrained(self.model_id, load_denoiser=False)
        return self._model

    def unload(self) -> None:
        with self._lock:
            self._model = None
            gc.collect()
            torch = _torch()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch = _torch()
        if torch is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

    def synthesize(self, text: str, ref_wav: Path, prompt_text: str, seed: int,
                   cfg: float = 2.0, steps: int = 10) -> tuple[np.ndarray, int]:
        torch = _torch()
        oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", MemoryError) if torch else MemoryError
        with self._lock:
            try:
                model = self._get_model()
                self._seed(int(seed))
                wav = model.generate(
                    text=text,
                    prompt_wav_path=str(ref_wav),
                    prompt_text=prompt_text,
                    reference_wav_path=str(ref_wav),
                    cfg_value=float(cfg),
                    inference_timesteps=int(steps),
                )
                sr = int(model.tts_model.sample_rate)
            except oom as e:
                self._model = None
                gc.collect()
                raise RuntimeError(
                    "GPU kehabisan memori — tutup proses lain yang memakai GPU atau perpendek kalimat."
                ) from e
            finally:
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return np.asarray(wav, dtype=np.float32).reshape(-1), sr


engine = Engine()
