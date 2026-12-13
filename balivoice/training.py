"""LoRA training runs: one folder per run under profiles/<p>/lora/run_NNN on Drive.

The VoxCPM 2.0.3 fine-tuning script runs as a background subprocess in its own session. Status
lives in run.json and is reconciled with reality on every read: a "running" run whose process is
gone (Colab restarted) reads as stopped, or finished if its last checkpoint reached num_iters.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from . import profiles, storage

MIN_SEGMENTS = 20
MIN_SECONDS = 180.0
LOG_TAIL = 8
RUN_RE = re.compile(r"^run_(\d{3})$")
STEP_RE = re.compile(r"^step_(\d{7})$")
LOG_RE = re.compile(r"\[train\] step (\d+): loss/diff: ([0-9.eE+-]+)")
INTERVAL_RE = re.compile(r"log interval: ([0-9.]+)s")
SCRIPT = Path(__file__).with_name("vendor") / "train_voxcpm_finetune.py"
BUSY = "Pelatihan sedang berjalan — hentikan dulu di langkah 2."


def _default_pretrained() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download("openbmb/VoxCPM2")


TRAIN_CMD: Callable[[Path], list[str]] = lambda cfg: [sys.executable, str(SCRIPT), "--config_path", str(cfg)]
PRETRAINED: Callable[[], str] = _default_pretrained


def _has_gpu() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


HAS_GPU: Callable[[], bool] = _has_gpu
NO_GPU = ("Pelatihan butuh GPU. Di Colab pilih Runtime → Change runtime type → GPU (L4 atau A100), "
          "lalu jalankan ulang semua sel.")


# ---------- paths ----------
def _lora_dir(profile: str) -> Path:
    return storage.profile_dir(profile) / "lora"


def run_dir(profile: str, run: str) -> Path:
    if not RUN_RE.match(run or ""):
        raise ValueError(f"Nama run tidak valid: {run!r}")
    return _lora_dir(profile) / run


def list_runs(profile: str) -> list[str]:
    d = _lora_dir(profile)
    return sorted(p.name for p in d.iterdir() if p.is_dir() and RUN_RE.match(p.name)) if d.is_dir() else []


def _steps(d: Path) -> list[int]:
    """Complete checkpoints, newest first. The trainer creates step_* before writing into it and writes
    training_state.json last, so a folder without it is a save that was cut off (SIGKILL, VM death)."""
    if not d.is_dir():
        return []
    return sorted((int(m.group(1)) for p in d.iterdir()
                   if p.is_dir() and (m := STEP_RE.match(p.name)) and (p / "training_state.json").is_file()),
                  reverse=True)


def _usable_steps(d: Path) -> list[int]:
    """Steps worth listing: step 0 is the untrained base the script saves first, and num_iters-1 a
    near-copy of the final step; both are pruned after exit, but are hidden before that too."""
    steps = _steps(d)
    num_iters = int((storage.read_json(d / "run.json", {}) or {}).get("num_iters") or 0)
    skip = {0} | ({num_iters - 1} if num_iters in steps else set())
    return [s for s in steps if s not in skip]


def checkpoints(profile: str) -> list[str]:
    """All checkpoints of a profile, newest run first, newest step first (`latest/` excluded)."""
    return [f"{run}/step_{s:07d}" for run in reversed(list_runs(profile))
            for s in _usable_steps(run_dir(profile, run))]


def checkpoint_path(profile: str, ckpt: str) -> Path:
    run, _, step = (ckpt or "").partition("/")
    if not STEP_RE.match(step):
        raise ValueError(f"Checkpoint tidak valid: {ckpt!r}")
    path = run_dir(profile, run) / step
    if not path.is_dir():
        raise ValueError(f"Checkpoint {ckpt} tidak ditemukan di Drive.")
    return path


# ---------- data ----------
def build_manifest(profile: str, dest: Path) -> int:
    segs = [s for s in profiles.load_segments(profile) if s["use"] and s["text"].strip()]
    seconds = sum(s["duration"] for s in segs)
    if len(segs) < MIN_SEGMENTS:
        raise ValueError(f"Data latih terlalu sedikit: {len(segs)} segmen dipakai, minimal {MIN_SEGMENTS} segmen "
                         "bertranskrip. Koreksi dan centang lebih banyak segmen di langkah 1.")
    if seconds < MIN_SECONDS:
        raise ValueError(f"Data latih terlalu sedikit: {seconds / 60:.1f} menit dipakai, minimal 3 menit. "
                         "Koreksi dan centang lebih banyak segmen di langkah 1.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"audio": str(profiles.segment_path(profile, s).resolve()), "text": s["text"].strip(),
             "duration": s["duration"]} for s in segs]
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, dest)
    return len(rows)


def write_config(dest: Path, *, pretrained_path: str, manifest: Path, save_path: Path, num_iters: int,
                 save_interval: int, learning_rate: float, r: int, alpha: int) -> None:
    import yaml

    cfg = {
        "pretrained_path": str(pretrained_path), "train_manifest": str(manifest), "val_manifest": "",
        "sample_rate": 16000, "out_sample_rate": 48000,
        "batch_size": 2, "grad_accum_steps": 8, "num_workers": 2,
        "num_iters": int(num_iters), "max_steps": int(num_iters), "log_interval": 10,
        "valid_interval": int(num_iters) + 1, "save_interval": int(save_interval),
        "learning_rate": float(learning_rate), "weight_decay": 0.01, "warmup_steps": 50,
        "max_batch_tokens": 8192, "max_grad_norm": 1.0,
        "save_path": str(save_path), "tensorboard": str(Path(save_path) / "logs"),
        "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0},
        "lora": {"enable_lm": True, "enable_dit": True, "enable_proj": False,
                 "r": int(r), "alpha": int(alpha), "dropout": 0.0},
    }
    dest.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


# ---------- status ----------
def _alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, PermissionError, ValueError):
        return False
    try:  # a zombie (exited, not yet reaped) is not alive
        with open(f"/proc/{int(pid)}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def _run_alive(d: Path, pid) -> bool:
    """The run's trainer is alive: the pid exists and (where /proc exists) runs this run's config."""
    if not _alive(pid):
        return False
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            args = f.read().decode("utf-8", "replace").split("\0")
    except OSError:
        return True
    return str(d / "config.yaml") in args


def _saved_step(d: Path) -> int:
    """Newest saved step: latest/training_state.json, or the newest step_* folder if latest/ is missing
    or half-written (the script rebuilds it with rmtree + copytree, which can fail on Drive)."""
    try:
        state = storage.read_json(d / "latest" / "training_state.json", {}) or {}
        latest = int(state.get("step", 0))
    except (ValueError, OSError, AttributeError):
        latest = 0
    return max([latest, *_steps(d)])


def _tail(path: Path, n: int = LOG_TAIL, offset: int = 0) -> list[str]:
    """Last n non-empty lines of a log, ignoring everything before byte `offset`."""
    if not path.exists():
        return []
    with open(path, "rb") as f:
        f.seek(max(offset, f.seek(0, 2) - 64 * 1024))
        lines = f.read().decode("utf-8", "replace").splitlines()
    return [l.rstrip() for l in lines if l.strip()][-n:]


def _live_status(d: Path, meta: dict) -> str:
    status = meta.get("status", "stopped")
    if status == "running" and not _run_alive(d, meta.get("pid")):
        return "finished" if _saved_step(d) >= int(meta.get("num_iters", 0)) else "stopped"
    return status


def run_info(profile: str, run: str) -> dict:
    d = run_dir(profile, run)
    meta = storage.read_json(d / "run.json", {}) or {}
    status = _live_status(d, meta)
    step, loss, eta = _saved_step(d), None, None
    logged = [(m, line) for line in _tail(d / "train.log", 50) if (m := LOG_RE.search(line))]
    if logged:
        m, line = logged[-1]
        step, loss = max(step, int(m.group(1)) + 1), float(m.group(2))
    num_iters = int(meta.get("num_iters", step) or step)
    step = min(step, num_iters)
    # only lines of the current process: the first interval after a (re)start also counts model loading
    fresh = [(m, line) for line in _tail(d / "train.log", 50, int(meta.get("log_offset") or 0))
             if (m := LOG_RE.search(line))]
    if status == "running" and len(fresh) >= 2:
        gap = int(fresh[-1][0].group(1)) - int(fresh[-2][0].group(1))
        if gap > 0 and (iv := INTERVAL_RE.search(fresh[-1][1])):
            eta = (num_iters - step) * float(iv.group(1)) / gap
    log = d / ("process.log" if status == "failed" else "train.log")
    return {**meta, "run": run, "status": status, "step": step, "num_iters": num_iters, "last_loss": loss,
            "eta_s": eta, "checkpoints": [f"step_{s:07d}" for s in _usable_steps(d)],
            "log_tail": _tail(log) or _tail(d / "process.log"), "can_resume": (d / "latest").is_dir()}


def active_run() -> tuple[str, str] | None:
    for profile in profiles.list_profiles():
        for run in list_runs(profile):
            meta = storage.read_json(run_dir(profile, run) / "run.json", {}) or {}
            if meta.get("status") == "running" and _run_alive(run_dir(profile, run), meta.get("pid")):
                return profile, run
    return None


# ---------- process ----------
def _prune(d: Path, num_iters: int) -> None:
    steps = _steps(d)
    if len(steps) > 1:
        # step 0 is the untrained base model, and num_iters - 1 duplicates num_iters
        drop = {0} | ({num_iters - 1} if num_iters in steps else set())
        for s in steps[1:]:
            if s in drop:
                shutil.rmtree(d / f"step_{s:07d}", ignore_errors=True)
            else:
                for f in ("optimizer.pth", "scheduler.pth"):
                    (d / f"step_{s:07d}" / f).unlink(missing_ok=True)


def _set_meta(d: Path, **changes) -> dict:
    with storage.LOCK:
        meta = {**(storage.read_json(d / "run.json", {}) or {}), **changes}
        storage.write_json(d / "run.json", meta)
        return meta


_REAPERS: dict[str, threading.Thread] = {}


def _launch(d: Path) -> None:
    prev = _REAPERS.get(str(d))
    if prev is not None:  # the previous process of this run may still be pruning / writing its status
        prev.join(timeout=120)
    train_log = d / "train.log"
    offset = train_log.stat().st_size if train_log.exists() else 0
    log = open(d / "process.log", "ab")
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(TRAIN_CMD(d / "config.yaml"), stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True, env=env, cwd=str(d))
    log.close()
    meta = _set_meta(d, status="running", pid=proc.pid, exit_code=None, stop_requested=False, log_offset=offset)

    def reap():
        code = proc.wait()
        try:  # leftover dataloader workers of a stopped run
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        done = _saved_step(d) >= int(meta["num_iters"])
        stopped_by_user = bool((storage.read_json(d / "run.json", {}) or {}).get("stop_requested"))
        # the trainer exits 0 after saving on SIGINT; -SIGINT means it was still loading the model.
        # Anything else (e.g. OOM while saving the stop checkpoint) is a failure, stop or not.
        if code != 0 and not (stopped_by_user and code == -signal.SIGINT):
            status = "failed"
        else:
            status = "finished" if done else "stopped"
        _prune(d, int(meta["num_iters"]))
        with storage.LOCK:  # compare-and-set: never overwrite the status of a newer process of this run
            current = storage.read_json(d / "run.json", {}) or {}
            if current.get("pid") == proc.pid:
                _set_meta(d, status=status, exit_code=code, ended_at=time.strftime("%Y-%m-%d %H:%M:%S"))

    t = threading.Thread(target=reap, daemon=True, name=f"reap-{d.name}")
    _REAPERS[str(d)] = t
    t.start()


def _refresh_pretrained(d: Path) -> None:
    """The base model path is the VM-local Hugging Face cache: re-resolve it on every resume, since a
    resumed run usually lives on a new Colab VM whose cache is empty."""
    import yaml

    cfg_path = d / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["pretrained_path"] = str(PRETRAINED())
    tmp = cfg_path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(tmp, cfg_path)


_START_LOCK = threading.Lock()


def _refuse_if_busy() -> None:
    if active_run():
        raise ValueError("Pelatihan lain sedang berjalan — hentikan dulu sebelum memulai yang baru.")


def start_run(profile: str, *, num_iters: int = 500, save_interval: int = 100, learning_rate: float = 1e-4,
              r: int = 32, alpha: int = 32, pretrained_path: str | None = None) -> str:
    if not HAS_GPU():  # VoxCPM's trainer autocasts with CUDA only; on CPU it crashes mid-step
        raise ValueError(NO_GPU)
    with _START_LOCK:
        _refuse_if_busy()
        counter = storage.profile_dir(profile) / "lora" / "last_run.json"
        runs = list_runs(profile)
        last = max(int(runs[-1][4:]) if runs else 0, int((storage.read_json(counter, {}) or {}).get("last", 0)))
        run = f"run_{last + 1:03d}"  # never reuse a deleted run's number: projects may still point at it
        d = run_dir(profile, run)
        tmp = d.with_name(run + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            build_manifest(profile, tmp / "manifest.jsonl")
            pretrained = pretrained_path or PRETRAINED()
            write_config(tmp / "config.yaml", pretrained_path=pretrained, manifest=d / "manifest.jsonl",
                         save_path=d, num_iters=num_iters, save_interval=save_interval,
                         learning_rate=learning_rate, r=r, alpha=alpha)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        storage.write_json(tmp / "run.json", {
            "run": run, "profile": profile, "status": "running", "pid": None,
            "num_iters": int(num_iters), "save_interval": int(save_interval),
            "learning_rate": float(learning_rate), "r": int(r), "alpha": int(alpha),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        os.replace(tmp, d)
        storage.write_json(counter, {"last": last + 1})
        _launch(d)
        return run


def resume_run(profile: str, run: str) -> None:
    if not HAS_GPU():
        raise ValueError(NO_GPU)
    with _START_LOCK:
        if (runs := list_runs(profile)) and run != runs[-1]:
            raise ValueError("Hanya run terakhir yang bisa dilanjutkan.")
        info = run_info(profile, run)
        if info["status"] == "finished":
            raise ValueError(f"{run} sudah selesai — mulai run baru untuk melatih lagi.")
        _refuse_if_busy()
        if not (run_dir(profile, run) / "latest").is_dir():
            raise ValueError(f"{run} belum punya checkpoint untuk dilanjutkan — mulai run baru.")
        _refresh_pretrained(run_dir(profile, run))
        _launch(run_dir(profile, run))


def stop_run(profile: str, run: str) -> None:
    """SIGINT to the trainer itself: it saves the current step and exits 0. Its dataloader workers
    are not signalled (they would print KeyboardInterrupt noise mid-save); the reaper kills them."""
    d = run_dir(profile, run)
    meta = storage.read_json(d / "run.json", {}) or {}
    if meta.get("status") == "running" and _run_alive(d, meta.get("pid")):  # never signal a stranger
        _set_meta(d, stop_requested=True)
        os.kill(int(meta["pid"]), signal.SIGINT)


def delete_run(profile: str, run: str) -> None:
    """Remove a whole run folder from Drive (checkpoints included). Projects pointing at it fall back
    to the newest remaining checkpoint, or LoRA off, the next time they are opened."""
    with _START_LOCK:
        d = run_dir(profile, run)
        if not d.is_dir():
            raise ValueError(f"{run} tidak ditemukan.")
        if run_info(profile, run)["status"] == "running":
            raise ValueError(f"{run} sedang berjalan — hentikan dulu sebelum menghapus.")
        reaper = _REAPERS.pop(str(d), None)
        if reaper is not None:
            reaper.join(timeout=120)
        shutil.rmtree(d)
