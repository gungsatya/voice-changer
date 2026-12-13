"""Stand-in for VoxCPM's train_voxcpm_finetune.py (tag 2.0.3) with the same observable behaviour:
YAML via --config_path, `[train] step N: …` lines in save_path/train.log, step_%07d/ folders saved at
step % save_interval == 0 and at num_iters - 1 and num_iters, a `latest/` copy, resume from
latest/training_state.json, and save-then-exit(0) on SIGINT/SIGTERM.

Env: FAKE_TRAIN_DELAY (seconds per step, default 0.05), FAKE_TRAIN_FAIL=1 (OOM, exit 1),
FAKE_TRAIN_STARTUP (seconds of 'model loading' before the SIGINT handler is installed)."""

import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import yaml

cfg = yaml.safe_load(open(sys.argv[sys.argv.index("--config_path") + 1], encoding="utf-8"))
save = Path(cfg["save_path"])
save.mkdir(parents=True, exist_ok=True)
num_iters, every = int(cfg["num_iters"]), int(cfg["save_interval"])
delay = float(os.environ.get("FAKE_TRAIN_DELAY", "0.05"))
log = open(save / "train.log", "a", encoding="utf-8")


def ckpt(step):
    folder = save / f"step_{step:07d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "lora_weights.safetensors").write_bytes(b"w")
    (folder / "lora_config.json").write_text(json.dumps({"base_model": cfg["pretrained_path"],
                                                         "lora_config": cfg["lora"]}))
    (folder / "optimizer.pth").write_bytes(b"o")
    (folder / "scheduler.pth").write_bytes(b"s")
    (folder / "training_state.json").write_text(json.dumps({"step": step}))
    shutil.rmtree(save / "latest", ignore_errors=True)
    shutil.copytree(folder, save / "latest")


if os.environ.get("FAKE_TRAIN_FAIL") == "1":
    print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", file=sys.stderr)
    sys.exit(1)

time.sleep(float(os.environ.get("FAKE_TRAIN_STARTUP", "0")))  # model loading, before the handler exists
state = save / "latest" / "training_state.json"
start = json.loads(state.read_text())["step"] if state.exists() else 0
cur = {"step": start}


def on_signal(signum, frame):
    print(f"Signal {signum} received. Saving checkpoint at step {cur['step']} ...", file=sys.stderr)
    if os.environ.get("FAKE_TRAIN_SAVE_CRASH") == "1":  # e.g. OOM while saving the stop checkpoint
        os._exit(1)
    ckpt(cur["step"])
    os._exit(0)


signal.signal(signal.SIGINT, on_signal)
signal.signal(signal.SIGTERM, on_signal)
print(f"Resuming training from step {start}" if start else "Starting training", flush=True)
for step in range(start, num_iters):
    cur["step"] = step
    time.sleep(delay)
    log.write(f"[train] step {step}: loss/diff: {1.0 / (step + 1):.6f}, loss/stop: 0.010000, "
              f"lr: 0.000100, epoch: {step / 5:.1f}, grad_norm: 1.0, log interval: {delay:.2f}s\n")
    log.flush()
    if step % every == 0 or step == num_iters - 1:
        ckpt(step)
ckpt(num_iters)
