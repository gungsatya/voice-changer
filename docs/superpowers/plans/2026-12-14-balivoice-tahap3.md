# BaliVoice Tahap 3 (Polish) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the remaining spec gaps and the deferred minors that a user would actually hit during the demo, and finish the README. No new features beyond the spec.

**Spec:** `docs/superpowers/specs/2026-12-13-balinese-voice-colab-design.md`, §5.4 (ETA, manual run deletion), §5.5, and §5.6 (next-step hints, human error messages).

**Scope, chosen by the builder (spec §1 says "Tahap 3: pemolesan tampilan dan README"):**
- Spec items not built yet: ETA in the training status, deleting a run with confirmation, and a next-step hint on every tab.
- Deferred minors that affect the demo:
  - "Hentikan" during model loading shows `gagal` with an OOM hint;
  - a half-written `training_state.json` breaks a timer tick;
  - "selesai" depends only on `latest/`;
  - punctuation-only sentence pieces are sent to TTS;
  - a Drive I/O error shows a generic message;
  - the profile summary and reference panel go stale after unticking **Pakai**.
- Privacy: the public `gradio.live` link serves every recording on Drive. Add an optional password, set in the notebook.

## Global Constraints

- All UI copy is in Indonesian.
- No change to the Drive layout, except deleting a whole `lora/run_NNN/` on explicit request.
- TDD for each behaviour, using the existing fakes. Full suite green after each task.

---

### Task 1: Training polish

**Files:** `balivoice/training.py`, `balivoice/ui.py`, `tests/test_training.py`, `tests/test_ui.py`.

- **`run_info` adds `eta_s: float | None`.**
  - Seconds per step come from the last two `[train]` lines: the `log interval` of the last line divided by the step difference.
  - `eta_s = (num_iters - step) * sec_per_step`, only while the run is `running`.
  - `_run_line` shows `· sisa ± N mnt` (minimum 1).
- **`stop_run` records `stop_requested: true` in `run.json`.**
  - The reaper maps a non-zero exit of a stop-requested process to `stopped`. This covers a SIGINT that arrives before the trainer installs its handler.
  - "Lanjutkan" is enabled only when `latest/` exists.
- **`_saved_step`:**
  - tolerates an unreadable or half-written `training_state.json` (treated as no data);
  - returns the max of `latest/` and the newest `step_*` folder.
- **`delete_run(profile, run)`:**
  - refuses while that run is running;
  - otherwise removes the run folder.
  - UI: an accordion `Kelola run` with a run dropdown, a checkbox `Ya, hapus permanen dari Drive`, and a button `Hapus run`. The button refuses without the checkbox.
- **Tests:**
  - `test_eta_from_log_intervals`;
  - `test_stop_before_handler_reads_stopped`: the fake trainer gets an env `FAKE_TRAIN_STARTUP` that sleeps before installing its handler;
  - `test_saved_step_tolerates_partial_json`;
  - `test_finished_from_step_folder_when_latest_missing`;
  - `test_delete_run_refused_while_running_then_ok`;
  - `test_delete_run_needs_confirmation` (UI);
  - `test_resume_disabled_without_latest` (UI).

### Task 2: Generation and UI polish

**Files:** `balivoice/text_split.py`, `balivoice/ui.py`, `balivoice/__main__.py`, `tests/test_projects.py`, `tests/test_ui.py`.

- **`split_sentences`:** a piece with no letter or digit is appended to the previous piece, or dropped if it is first.
- **`_friendly`:** also catches `OSError` and shows "Google Drive tidak bisa dibaca/ditulis — pastikan Drive masih terhubung (jalankan ulang sel 2), lalu coba lagi." plus the short reason.
- **Next-step hints:**
  - `project_summary` adds a line:
    - no checkpoint for the project's profile: "Belum ada checkpoint — latih dulu di langkah 2, atau generate tanpa LoRA.";
    - any sentence pending: "Langkah berikutnya: **Generate semua kalimat**.";
    - all generated but not all OK: "Dengarkan tiap kalimat, **Ulang** yang kurang pas, centang **OK**, lalu **Gabungkan**.";
    - all OK: "Semua kalimat OK — tekan **Gabungkan → WAV**."
  - `train_data_summary` ends with a next-step line when data is enough and there are no runs.
- **Stale panels:** after `Pakai` changes, or after a segment text is saved, refresh `prof_md` and the reference panel.
- **Optional password:**
  - `ui.launch(share, port, password=None)` passes `auth=("bali", password)` when a password is set;
  - `__main__` reads `--password` or env `BALIVOICE_PASSWORD`;
  - the notebook gets `PASSWORD = ""  # @param`.
- **Tests:**
  - `test_split_attaches_punctuation_only_pieces`;
  - `test_drive_errors_are_friendly`;
  - `test_project_summary_next_steps`;
  - `test_launch_auth_from_password`;
  - `test_use_toggle_refreshes_summary_wiring`.

### Task 3: README and final check

**Files:** `README.md`, `BaliVoice.ipynb`.

- README:
  - a short "Untuk demo" checklist (GPU, run order, what to show);
  - a "Pemecahan masalah" section: ASR env, OOM, expired link, Drive disconnect, resume after a dead session;
  - the password option.
- Browser check with Playwright against the demo server with fakes, covering all three tabs: next-step hints visible, run deletion, ETA shown while training, no page errors.
- Push.

## Review Focus

1. Deleting a run that a project points at: the project's checkpoint falls back to the newest one that remains (`lora_view`), or LoRA turns off if none remain. Generation never crashes on a stale path.
2. A password set only through the environment still applies when the notebook launches the app.
