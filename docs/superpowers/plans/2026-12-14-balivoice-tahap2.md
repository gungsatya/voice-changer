# BaliVoice Tahap 2 (LoRA Training) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fill tab **2 · Latih** and add LoRA to **3 · Buat Pidato**.

- Tab 2 trains a VoxCPM2 LoRA from a profile's edited segments as a background subprocess. It has live progress, stop, and resume, and every run is a separate folder on Drive.
- Tab 3 can generate with a chosen `run / step` checkpoint plus the reference clip, or with LoRA switched off.

**Architecture:**
- New module `balivoice/training.py`. It builds the manifest and YAML config, then launches the vendored VoxCPM 2.0.3 training script with `sys.executable`. The child runs in its own process group. Status lives in `run.json`, and progress is parsed from `train.log`.
- The UI polls with `gr.Timer`.
- `tts.Engine` learns to load a LoRA. It reads `lora_config.json` so r/alpha match, uses `load_lora` to switch checkpoints, and uses `set_lora_enabled` for the toggle.
- Projects store `lora` (bool) and `checkpoint` (relative path).

**Tech Stack:** voxcpm 2.0.3 (pinned), its `scripts/train_voxcpm_finetune.py` from tag `2.0.3` (vendored, Apache-2.0), tensorboardX, huggingface_hub `snapshot_download`, Gradio 6 `gr.Timer`.

**Spec:** `docs/superpowers/specs/2026-12-13-balinese-voice-colab-design.md` §5.4, the LoRA parts of §5.5, and §3 (one GPU job at a time).

## Facts verified against voxcpm 2.0.3 (installed locally)

- Repo HEAD's training script imports `voxcpm.core.resolve_model_path`, which does **not** exist in pip 2.0.3. The script at tag `2.0.3` does not, but it needs `pretrained_path` to be a **local directory**. Use `snapshot_download("openbmb/VoxCPM2")`.
- `VoxCPM.from_pretrained(lora_weights_path=…)` without `lora_config` builds a **default r=8/alpha=16** config and ignores `lora_config.json`. We train with r=32, so we must pass `LoRAConfig(**json["lora_config"])` from `voxcpm.model.voxcpm2` ourselves.
- Checkpoints are written to `save_path/step_%07d/`, containing `lora_weights.safetensors`, `lora_config.json`, `optimizer.pth`, `scheduler.pth`, and `training_state.json`. `save_path/latest/` is a copy of the newest.
- On resume the script reads `latest/`. On SIGINT/SIGTERM it saves the current step, then `os._exit(0)`.
- Log lines are appended to `save_path/train.log`, e.g. `[train] step 120: loss/diff: 0.412000, loss/stop: 0.010000, lr: 0.000090, epoch: 26.0, grad_norm: 1.2, log interval: 8.31s`.

## Global Constraints

- **Drive layout:** `profiles/<p>/lora/run_NNN/` holds `run.json`, `config.yaml`, `manifest.jsonl`, `train.log`, `step_XXXXXXX/`, and `latest/`. `run_NNN` is zero-padded to 3 digits and never overwritten.
- **"Latih"** always creates a new run. **"Lanjutkan"** is offered only for the newest run whose status is not `finished`.
- **Defaults (my call, editable in the UI):**
  - visible: `num_iters=500`, `save_interval=100`;
  - advanced: `learning_rate=1e-4`, `lora r=32 alpha=32`;
  - fixed: `batch_size=2`, `grad_accum_steps=8`, `warmup_steps=50`, `max_steps=num_iters`, `max_batch_tokens=8192`, `num_workers=2`, `sample_rate=16000`, `out_sample_rate=48000`, LoRA `enable_lm/enable_dit=true`, `enable_proj=false`.
- **Manifest:** used segments only (`use and text`), with `{"audio": <abs path>, "text": <text>}`. Fewer than 20 segments, or less than 3 min used, is refused with an Indonesian message.
- **Disk:** after the process exits, delete `optimizer.pth` and `scheduler.pth` from every `step_*` folder except the newest. `latest/` keeps its own copy for resume.
- **GPU exclusivity:**
  - starting training calls `ui.ENGINE.unload()`;
  - while a run is `running`, ASR, segmenting and generation raise `ValueError("Pelatihan sedang berjalan — hentikan dulu di langkah 2.")`;
  - only one run can be running across all profiles.
- **Statuses:** `running | stopped | finished | failed`. A `running` run whose pid is not alive (Colab restarted) reads as `stopped`.
- **Copy:** all UI copy is in Indonesian.
- **Pin:** `voxcpm==2.0.3` (this also fixes the deferred "seed handling" minor) and add `tensorboardX`.

## Review Focus

1. **Colab session dies mid-training.** On next app start the run shows `stopped` (not `running`), "Lanjutkan" resumes from `latest/`, and no other run can start until it is resumed or a new one begins. Test: `test_dead_pid_reads_as_stopped`.
2. **User edits transcripts after a run started.** That run keeps its own `manifest.jsonl` snapshot. A new "Latih" picks up the edits. Test: `test_manifest_is_snapshot_per_run`.
3. **Generation with LoRA on a profile with no checkpoints.** The toggle is forced off with a note. Calling generate with `lora=True` and no checkpoint raises a clear Indonesian error. Test: `test_generate_lora_without_checkpoint_errors`.
4. **Switching between runs trained with different r.** The engine reloads the base model with the matching config instead of loading mismatched weights. Test: `test_engine_reloads_on_lora_config_change`.
5. **Training crashes** (OOM, missing package). The run becomes `failed`, and the UI shows the last log/stderr lines. Test: `test_failed_process_status_and_tail`.

---

### Task 1: Training runs (manifest, config, process, status)

**Files:** Create `balivoice/training.py`, `balivoice/vendor/__init__.py`, `balivoice/vendor/train_voxcpm_finetune.py` (copied verbatim from VoxCPM tag `2.0.3`, plus an Apache-2.0 attribution header), `tests/fake_train.py`, `tests/test_training.py`. Modify `requirements.txt`.

**Interfaces (produces):**
- `list_runs(profile) -> list[str]`: `["run_001", …]`.
- `run_dir(profile, run) -> Path`.
- `run_info(profile, run) -> dict`: `run.json` with live status, plus `step`, `num_iters`, `last_loss`, `checkpoints: list[str]` (e.g. `"step_0000100"`), and `log_tail: list[str]` (last 8 lines).
- `build_manifest(profile, dest: Path) -> int`: number of rows. Raises `ValueError` on too little data.
- `write_config(dest: Path, *, pretrained_path: str, manifest: Path, save_path: Path, num_iters: int, save_interval: int, learning_rate: float, r: int, alpha: int) -> None`.
- `start_run(profile, *, num_iters=500, save_interval=100, learning_rate=1e-4, r=32, alpha=32, pretrained_path=None) -> str`. It creates `run_NNN`, snapshots the manifest, writes the config, launches the process, and returns the run name.
- `resume_run(profile, run) -> None`.
- `stop_run(profile, run) -> None`: SIGINT to the process group.
- `active_run() -> tuple[str, str] | None`: `(profile, run)` of the run that is actually alive.
- `checkpoints(profile) -> list[str]`: `"run_001/step_0000100"` entries, newest run first, then newest step first. `latest` is excluded.
- `checkpoint_path(profile, ckpt: str) -> Path`.
- Module hooks for tests:
  - `TRAIN_CMD: Callable[[Path], list[str]]`, defaulting to `[sys.executable, <vendored script>, "--config_path", cfg]`;
  - `PRETRAINED: Callable[[], str]`, defaulting to `snapshot_download("openbmb/VoxCPM2")`.
- The process is launched with `start_new_session=True`. stdout/stderr are appended to `run_dir/process.log`. A reaper thread waits on the child and then:
  - sets `finished` when the exit code is 0 and `training_state` step ≥ `num_iters`;
  - sets `stopped` when the exit code is 0 and the run is not complete;
  - sets `failed` when the exit code is non-zero;
  - then prunes optimizer and scheduler files.

`tests/fake_train.py` reads the YAML for `save_path`, `num_iters` and `save_interval`. Every 0.05 s it appends `[train] step N: loss/diff: …` to `train.log`. At each save it creates `step_%07d/` with dummy `lora_weights.safetensors`, `lora_config.json`, `optimizer.pth` and `scheduler.pth`, plus a copy in `latest/` and `training_state.json`. On SIGINT it saves and exits 0. It resumes from `latest/training_state.json`. With env `FAKE_TRAIN_FAIL=1` it prints "CUDA out of memory" and exits 1.

- [ ] **Step 1:** Write the tests:
  - `test_manifest_rows_and_refusal`;
  - `test_manifest_is_snapshot_per_run`;
  - `test_config_yaml_values`: parse the YAML and assert every fixed default and that `max_steps == num_iters`;
  - `test_start_runs_to_finished_and_prunes`: poll ≤10 s; expect status `finished`, checkpoints `["run_001/step_0000040", …]`, and that only the newest step folder still has `optimizer.pth`;
  - `test_stop_then_resume`;
  - `test_failed_process_status_and_tail`;
  - `test_dead_pid_reads_as_stopped`;
  - `test_second_start_refused_while_running`;
  - `test_new_run_numbering`.
- [ ] **Step 2:** Run `python3 -m pytest tests/test_training.py -q`. Expected: FAIL (import error).
- [ ] **Step 3:** Implement. Vendor the script with `git show 2.0.3:scripts/train_voxcpm_finetune.py`. In `requirements.txt`, pin `voxcpm==2.0.3` and add `tensorboardX`.
- [ ] **Step 4:** Run `python3 -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit with message "Add LoRA training runs".

### Task 2: LoRA in the TTS engine and projects

**Files:** Modify `balivoice/tts.py`, `balivoice/projects.py`, `tests/test_projects.py`.

**Interfaces:**
- `Engine.synthesize(text, ref_wav, prompt_text, seed, cfg=2.0, steps=10, lora_path: Path | None = None)`.
  - If `lora_path` is given: read `lora_path/lora_config.json`, then build `voxcpm.model.voxcpm2.LoRAConfig(**cfg["lora_config"])`. If the loaded model's LoRA config differs (or the model was loaded without one), reload with `from_pretrained(MODEL_ID, load_denoiser=False, lora_config=cfg)`. Then call `load_lora(str(lora_path))` if it differs from the current one, and `set_lora_enabled(True)`.
  - If `lora_path` is `None` and the model has LoRA: call `set_lora_enabled(False)`.
- Projects get two new fields:
  - `lora: bool` (default `False`) and `checkpoint: str | None` (default `None`);
  - `update_settings(name, *, cfg=None, steps=None, lora=None, checkpoint=None)`;
  - `generate_sentence` passes `lora_path = training.checkpoint_path(profile, checkpoint)` when `lora`, and raises `ValueError("Belum ada checkpoint LoRA untuk profil ini — latih dulu di langkah 2, atau matikan LoRA.")` when `lora` is set but the checkpoint is missing.
- `generate_sentence` and `generate_missing` raise the training-running error from Global Constraints when `training.active_run()` is not `None`.

- [ ] **Step 1:** Write the tests. Update the existing `FakeEngine.synthesize` signature to `**kw`. Add:
  - `test_generate_with_lora_passes_checkpoint`;
  - `test_generate_lora_without_checkpoint_errors`;
  - `test_generate_refused_while_training`;
  - `test_engine_reloads_on_lora_config_change`: fake VoxCPM records `from_pretrained` calls, `load_lora` and `set_lora_enabled`. Two checkpoints with r=32 load the model once; switching to r=16 reloads; `lora_path=None` calls `set_lora_enabled(False)`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `python3 -m pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit with message "Generate with LoRA checkpoints".

### Task 3: UI — tab 2 · Latih and LoRA controls in tab 3

**Files:** Modify `balivoice/ui.py`, `tests/test_ui.py`, `README.md`.

**Tab 2 layout (Indonesian):**
- Summary of the active profile: used segments and duration, with a refusal note if it is too little data.
- Settings: number slider `Jumlah iterasi` (100–2000, step 100, default 500), `Simpan checkpoint setiap` (50–500, default 100), and accordion `Lanjutan` with learning rate and LoRA rank.
- Buttons: `Latih (run baru)` (primary), `Hentikan`, `Lanjutkan run terakhir`.
- Run status card: run name, status label (`berjalan` / `dihentikan` / `selesai` / `gagal`), a progress line `langkah N / M · loss X`, and a `gr.Code` log tail. A `gr.Timer(5)` refreshes it only while a run is running.
- A table of runs: run, status, steps, checkpoints, date.
- Note: "Dengarkan hasil tiap checkpoint di langkah 3 — checkpoint terakhir belum tentu yang terbaik."

**Tab 3:**
- In `Pengaturan lanjutan`, but visible near the top: a `Pakai LoRA` checkbox and a `Checkpoint` dropdown fed from `training.checkpoints(profile)`, both saved to the project.
- With no checkpoints, the checkbox is disabled and shows "Belum ada checkpoint — latih di langkah 2."
- Changing the checkpoint or the toggle does not reset sentence statuses (the user decides what to regenerate).

**Handlers:**
- `h_train_start(profile, iters, every, lr, r)`;
- `h_train_stop(profile)`;
- `h_train_resume(profile)`;
- `train_view(profile) -> (md, log, table, timer_active)`;
- `h_lora_settings(project, lora, ckpt)`.

`h_segment`, `h_transcribe`, `h_generate_all` and `h_regenerate` get the training guard through `projects` and `training.active_run()`.

- [ ] **Step 1:** Write the tests using the fake trainer:
  - `test_train_handlers_flow`: start, poll until finished, the checkpoints dropdown has entries, project LoRA settings are saved, and generate passes `lora_path`;
  - `test_train_start_refused_with_little_data`;
  - `test_asr_refused_while_training`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `python3 -m pytest -q`. Expected: all pass. Then check it in the browser with Playwright against the demo server and the fake trainer: tab 2 renders, the timer updates the step, stop and resume work, and there are no page errors.
- [ ] **Step 5:** Update README section "2 · Latih" (how to train, how to pick a checkpoint by ear, Drive space note). Commit with message "Add training tab and LoRA controls", then push.
