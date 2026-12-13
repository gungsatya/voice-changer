"""Lazy-loaded VoxCPM2 wrapper: ultimate cloning from the reference clip, optionally with a LoRA."""

import gc
import json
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
        self._lora_cfg = None  # dict the model was built with (None = no LoRA layers)
        self._lora_path = None  # checkpoint folder whose weights are loaded
        self._lock = threading.Lock()

    def _get_model(self, lora_cfg: dict | None = None):
        """The model, rebuilt when a LoRA needs layers of another shape (VoxCPM 2.0.3 only accepts
        lora_config at load time, and silently defaults to r=8 if it is left out)."""
        if self._model is not None and lora_cfg is not None and lora_cfg != self._lora_cfg:
            self._drop()
        if self._model is None:
            from voxcpm import VoxCPM

            kw = {}
            if lora_cfg is not None:
                from voxcpm.model.voxcpm2 import LoRAConfig

                kw["lora_config"] = LoRAConfig(**lora_cfg)
            self._model = VoxCPM.from_pretrained(self.model_id, load_denoiser=False, **kw)
            self._lora_cfg, self._lora_path = lora_cfg, None
        return self._model

    def _drop(self) -> None:
        self._model = self._lora_cfg = self._lora_path = None
        torch = _torch()
        if torch is not None:
            # VoxCPM compiles with torch.compile (CUDA graphs); their memory pools outlive the model
            # unless dynamo's caches are reset, which would starve a training run of GPU memory.
            dynamo = getattr(torch, "_dynamo", None)
            if dynamo is not None:
                dynamo.reset()
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _apply_lora(self, model, lora_path: Path | None) -> None:
        if lora_path is None:
            if self._lora_cfg is not None:
                model.set_lora_enabled(False)
            return
        if str(lora_path) != self._lora_path:
            loaded, skipped = model.load_lora(str(lora_path))
            if not loaded:
                raise RuntimeError(f"Bobot LoRA di {lora_path.name} tidak cocok dengan model "
                                   f"({len(skipped)} parameter dilewati).")
            self._lora_path = str(lora_path)
        model.set_lora_enabled(True)

    def unload(self) -> None:
        with self._lock:
            self._drop()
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
                   cfg: float = 2.0, steps: int = 10, lora_path: Path | None = None) -> tuple[np.ndarray, int]:
        lora_cfg = None
        if lora_path is not None:
            lora_path = Path(lora_path)
            info = json.loads((lora_path / "lora_config.json").read_text(encoding="utf-8"))
            lora_cfg = info["lora_config"]
        torch = _torch()
        oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", MemoryError) if torch else MemoryError
        with self._lock:
            try:
                model = self._get_model(lora_cfg)
                self._apply_lora(model, lora_path)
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
                self._drop()
                raise RuntimeError(
                    "GPU kehabisan memori — tutup proses lain yang memakai GPU atau perpendek kalimat."
                ) from e
            finally:
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return np.asarray(wav, dtype=np.float32).reshape(-1), sr


engine = Engine()
