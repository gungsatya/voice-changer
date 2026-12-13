# BaliVoice Tahap 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Colab notebook that launches an Indonesian-language Gradio app (public `gradio.live` link). The app turns one long Balinese WAV into edited, transcribed 3–15 s segments, and generates a ~5-minute Balinese speech sentence by sentence with VoxCPM2 zero-shot cloning: regenerate per sentence, then merge into one WAV. All state lives on Google Drive.

**Architecture:** One Python package `balivoice/`. It has pure, testable modules (storage, audio, segmenting, sentence splitting, profiles, projects) and two GPU adapters:
- `tts.py` wraps VoxCPM2 and is lazily loaded.
- `asr.py` runs `asr_worker.py` as a subprocess in a separate virtualenv with Omnilingual ASR.

`ui.py` builds the Gradio Blocks and calls only the module functions. Tests use fake TTS/VAD/ASR, so no GPU is needed.

**Tech Stack:** Python 3.12 (Colab), Gradio 6, VoxCPM2 (`voxcpm`), Omnilingual ASR (`omnilingual-asr`, own venv via `uv`), silero-vad, numpy, soundfile, scipy, ffmpeg, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-balinese-voice-colab-design.md`. Tahap 1 = spec §5.1, §5.2, §5.3, §5.5 without LoRA, §5.6 basics, §5.7, §5.8 deletions. Tahap 2 (training) gets its own plan.

## Global Constraints

- **UI copy:** all user-visible copy is in Bahasa Indonesia. Tabs are `1 · Siapkan Data`, `2 · Latih`, `3 · Buat Pidato`. Tab 2 shows only "Pelatihan LoRA tersedia di Tahap 2." for now.
- **Data root:** env `BALIVOICE_ROOT`, default `/content/drive/MyDrive/BaliVoice`. Layout is exactly spec §5.2, minus `lora/`.
- **Names:** profile and project names match `^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$`.
- **Writes:** every JSON write is atomic (write `.tmp`, then `os.replace`).
- **Segments:** 3–15 s, 16 kHz mono PCM_16, peak-normalized to 0.95. Files are named `segments/0001.wav`, etc.
- **ASR:** model card default `omniASR_LLM_1B_v2` (≈6 GiB VRAM), language `ban_Latn`. Every clip is < 40 s.
- **TTS:** model `openbmb/VoxCPM2`. Defaults: `cfg_value=2.0`, `inference_timesteps=10`. Ultimate cloning passes the reference clip as both `prompt_wav_path` and `reference_wav_path`, with its text as `prompt_text`.
- **Sentence split:** split on `.`, `!`, `?` and newlines. Pieces longer than 200 chars are split again at commas.
- **Merge:** default pause 0.4 s, 10 ms fades at the joins. Output is 48 kHz `final.wav`.
- **Concurrency:** one GPU job at a time (`queue(default_concurrency_limit=1)` plus a lock in `tts.py`).
- **Deletions:** delete `app.py`, `voice_manager.py`, `tts_engine.py`, `test_app.py`. Leave `PRD.md` untouched.

## Review Focus

1. **Browser refresh or new Colab session mid-edit.** The editor must reload every segment's edited text and `pakai` flag from Drive, never from in-memory state. Test: `test_profile_roundtrip_from_disk`.
2. **Generate-all interrupted halfway** (error or stop). Finished sentences stay on disk with `status="generated"`. Re-running generates only the missing ones. Test: `test_generate_missing_skips_done`.
3. **Reference clip missing.** This happens when no segment is 5–15 s with text and `pakai`, or when the chosen reference was later unticked. Generation raises a clear Indonesian error instead of a traceback. Test: `test_generate_without_reference_errors`.
4. **Uploaded file is not WAV** (mp3/m4a from a phone), or is stereo/44.1 kHz. It must still be converted and segmented. Test: `test_load_audio_converts_stereo_44k`.
5. **Text with no sentence punctuation**, a single huge paragraph, or blank lines. The splitter must still produce pieces ≤ 200 chars where commas allow, and no empty pieces. Test: `test_split_long_without_periods`.

---

### Task 1: Storage, audio utilities, repo cleanup

**Files:**
- Delete: `app.py`, `voice_manager.py`, `tts_engine.py`, `test_app.py`
- Create: `balivoice/__init__.py`, `balivoice/storage.py`, `balivoice/audio.py`, `requirements.txt` (rewrite), `requirements-dev.txt`, `tests/conftest.py`, `tests/test_storage_audio.py`

**Interfaces:**
- Produces, in `storage.py`:
  - `root() -> Path`: reads `BALIVOICE_ROOT` on every call.
  - `profile_dir(name) -> Path` and `project_dir(name) -> Path`: validate the name, raising `ValueError` with Indonesian text.
  - `read_json(path, default=None)`, `write_json(path, obj)` (atomic), `list_names(kind: Literal["profiles","projects"]) -> list[str]`.
- Produces, in `audio.py`:
  - `load_audio(path, sr) -> np.ndarray`: float32 mono. Uses ffmpeg via subprocess, so any input format works.
  - `write_wav(path, audio, sr)`: PCM_16.
  - `peak_normalize(audio, peak=0.95)`.
  - `concat_with_pauses(clips: list[np.ndarray], sr, pause_s=0.4, fade_ms=10) -> np.ndarray`.
- `tests/conftest.py`: fixture `tmp_root` sets `BALIVOICE_ROOT` to `tmp_path`.

- [ ] **Step 1: Write the failing tests**
  - `test_invalid_names_rejected`: `"../x"`, `"a"`, `""`, `"a b"` raise `ValueError`.
  - `test_write_json_atomic`: no `.tmp` is left behind, and a round-trip gives an equal dict.
  - `test_load_audio_converts_stereo_44k`: write a stereo 44.1 kHz 2 s file. `load_audio(p, 16000)` returns 1-D with `len == 32000 ± 160`.
  - `test_concat_with_pauses`: two 1 s clips at 48 kHz with `pause_s=0.4` give length 2.4 s × 48000. The middle 0.4 s is all zeros.
- [ ] **Step 2:** Run `pytest tests/test_storage_audio.py -v`. Expected: FAIL (import error).
- [ ] **Step 3:** Implement the interfaces above.
  - `requirements.txt`: `voxcpm>=2.0.3`, `gradio>=6,<7`, `silero-vad>=6`, `soundfile`, `scipy`, `numpy`.
  - `requirements-dev.txt`: `pytest`, `numpy`, `soundfile`, `scipy`, `gradio>=6,<7`.
- [ ] **Step 4:** Run `pytest -v`. Expected: PASS.
- [ ] **Step 5:** Commit with message "Replace local app with balivoice package: storage and audio utils".

### Task 2: Segmenter

**Files:** Create `balivoice/segmenter.py`, `tests/test_segmenter.py`

**Interfaces:**
- Produces `plan_segments(speech: list[tuple[float,float]], total_s: float, min_s=3.0, max_s=15.0) -> list[tuple[float,float]]`. This is pure. Algorithm:
  1. Greedily merge consecutive speech regions while the merged span stays ≤ `max_s`. Cut at the midpoint of the gap between regions.
  2. Split a single region longer than `max_s` into equal parts ≤ `max_s`.
  3. Merge a final piece shorter than `min_s` into its neighbour if the result stays ≤ `max_s`. Otherwise drop it.
- Produces `detect_speech(audio16k: np.ndarray) -> list[tuple[float,float]]`: silero-vad `get_speech_timestamps(..., return_seconds=True)`. The import happens inside the function.
- Produces `segment_file(src: Path, out_dir: Path, detect=detect_speech) -> list[dict]`. It writes `0001.wav`… (16 kHz, peak-normalized) and returns `[{id, file, start, end, duration}]`.

- [ ] **Step 1:** Write the tests:
  - `test_plan_merges_short_regions`: regions every 2 s of 1.5 s speech over 60 s. Every output is 3–15 s, and outputs are contiguous and non-overlapping.
  - `test_plan_splits_long_region`: one region (0, 40) gives 3 pieces, each ≤ 15.
  - `test_plan_drops_tiny_tail`.
  - `test_segment_file_with_fake_detect`: 30 s of noise with `detect=lambda a: [(0,10),(11,20),(21,29)]` produces files that exist at 16 kHz, with durations matching.
- [ ] **Step 2:** Run `pytest tests/test_segmenter.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `pytest -v`. Expected: PASS.
- [ ] **Step 5:** Commit with message "Add VAD-based segmenter".

### Task 3: Profiles (segments.json, editing, reference choice)

**Files:** Create `balivoice/profiles.py`, `tests/test_profiles.py`

**Interfaces:**
- Consumes: `storage`, `audio`, `segmenter.segment_file`.
- Produces:
  - `create_profile(name, upload_path, notes="") -> dict`:
    - copies the upload to `source.<ext>`;
    - writes `profile.json` with `{name, notes, created_at, reference_id: None, stage: "created"}`;
    - an existing name raises `ValueError("Profil '<n>' sudah ada.")`.
  - `run_segmentation(name, detect=None) -> list[dict]`:
    - writes `segments.json`, where each segment is `{id, file, start, end, duration, asr_text: "", text: "", use: True}`;
    - sets `stage="segmented"`.
  - `load_segments(name) -> list[dict]`, `save_segments(name, segs)`.
  - `update_segment(name, seg_id, *, text=None, use=None) -> dict`:
    - reads and writes Drive on every call;
    - empty text forces `use=False`.
  - `apply_asr(name, texts: dict[int,str])`: sets `asr_text` and `text` and sets `stage="transcribed"`. It never overwrites a `text` the user already edited (`text != asr_text`).
  - `used_duration(name) -> float`.
  - `suggest_reference(name) -> int | None`: among segments with `use` and non-empty text and 5 ≤ duration ≤ 15, pick the one closest to 10 s.
  - `set_reference(name, seg_id)`.
  - `get_reference(name) -> tuple[Path, str]`: returns the wav path and text. Raises `ValueError` with "Klip referensi belum dipilih atau tidak lagi dipakai." when there is none, or when it is no longer used or has empty text.
  - `list_profiles() -> list[str]`.

- [ ] **Step 1:** Write the tests:
  - `test_create_duplicate_rejected`.
  - `test_profile_roundtrip_from_disk`: update text and `use`, then a fresh `load_segments` reflects them.
  - `test_empty_text_unuses`.
  - `test_apply_asr_keeps_user_edits`.
  - `test_suggest_reference_prefers_10s`.
  - `test_get_reference_errors_when_unused`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `pytest -v`. Expected: PASS.
- [ ] **Step 5:** Commit with message "Add profile and segment management".

### Task 4: ASR subprocess

**Files:** Create `balivoice/asr_worker.py`, `balivoice/asr.py`, `tests/test_asr.py`, `tests/fake_asr_worker.py`

**Interfaces:**
- `asr_worker.py`:
  - standalone and stdlib-only at import time;
  - usage: `python asr_worker.py job.json out.json`;
  - the job is `{"files": [...], "lang": "ban_Latn", "model_card": "...", "batch_size": 4}`;
  - transcribes in batches with `ASRInferencePipeline(model_card=...).transcribe(files, lang=[lang]*n, batch_size=...)`;
  - after each batch it prints `PROGRESS <done> <total>`;
  - at the end it writes `out.json` as `{"texts": [...]}`;
  - on exception it prints `ERROR <msg>` and exits with code 1.
- `asr.py`: `transcribe(files: list[Path], on_progress: Callable[[int,int],None]) -> list[str]`.
  - The worker interpreter comes from env `BALIVOICE_ASR_PYTHON` (default `/content/asr-env/bin/python`). The worker script comes from env `BALIVOICE_ASR_WORKER` (default: the bundled `asr_worker.py`). Model card comes from `BALIVOICE_ASR_MODEL`.
  - It reads stdout line by line.
  - A non-zero exit raises `RuntimeError("Transkripsi gagal: <last ERROR line>")`.

- [ ] **Step 1:** Write the tests. `tests/fake_asr_worker.py` mimics the protocol, returning `"teks <basename>"`. Tests:
  - `test_transcribe_with_fake_worker`: progress callbacks are monotonic, and texts are aligned to files.
  - `test_transcribe_worker_error`: the fake worker fails when the file name contains "bad", and `RuntimeError` is raised.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `pytest -v`. Expected: PASS.
- [ ] **Step 5:** Commit with message "Add Omnilingual ASR subprocess runner".

### Task 5: Sentence split, TTS engine, speech projects

**Files:** Create `balivoice/text_split.py`, `balivoice/tts.py`, `balivoice/projects.py`, `tests/test_projects.py`

**Interfaces:**
- `text_split.split_sentences(text: str, max_chars=200) -> list[str]`.
- `tts.Engine`:
  - `synthesize(text, ref_wav: Path, prompt_text: str, seed: int, cfg=2.0, steps=10) -> tuple[np.ndarray, int]`;
  - the model loads lazily (`VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)`);
  - it seeds `random`, `numpy` and `torch` before `generate`;
  - CUDA OOM is turned into `RuntimeError("GPU kehabisan memori — ...")`;
  - `engine = Engine()` is a module singleton;
  - `unload()` frees the model.
- `projects.py`:
  - `create_project(name, profile, text) -> dict`. `project.json` is `{name, profile, pause_s: 0.4, cfg: 2.0, steps: 10, sentences: [{idx, text, seed: None, file: None, status: "pending"}]}`, where `status ∈ pending|generated|ok`.
  - `load_project(name)`, `list_projects()`.
  - `update_sentence(name, idx, *, text=None, ok=None)`. Changing the text resets status to `pending`.
  - `generate_sentence(name, idx, engine, new_seed=True) -> dict`: writes `sentences/0001.wav` and sets `status="generated"`.
  - `generate_missing(name, engine, on_progress) -> int`: only sentences whose status is `pending`.
  - `merge(name, pause_s) -> tuple[Path, int]`: requires every sentence to have a file, otherwise raises `ValueError`. It writes `final.wav` and returns `(path, n_not_ok)` for the warning.

- [ ] **Step 1:** Write the tests, using `FakeEngine` (returns 0.5 s of a sine at 48 kHz and records calls):
  - `test_split_basic` with `"Om Swastyastu. Rahajeng semeng!\n\nSuksma?"` gives 3 pieces.
  - `test_split_long_without_periods`: a 450-char comma text with no periods gives pieces all ≤ 200 and non-empty.
  - `test_generate_missing_skips_done`: after one sentence is generated, `generate_missing` calls the engine `n-1` times.
  - `test_regenerate_changes_seed`.
  - `test_edit_text_resets_status`.
  - `test_merge_length_and_warning`.
  - `test_merge_requires_all_files`.
  - `test_generate_without_reference_errors`: the profile has no reference, and the message contains "Klip referensi".
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. `generate_sentence` gets the reference through `profiles.get_reference(project.profile)`.
- [ ] **Step 4:** Run `pytest -v`. Expected: PASS.
- [ ] **Step 5:** Commit with message "Add sentence splitting, TTS engine and speech projects".

### Task 6: Gradio UI, notebook, setup script, README

**Files:** Create `balivoice/ui.py`, `balivoice/__main__.py`, `scripts/setup_colab.sh`, `BaliVoice.ipynb`, `tests/test_ui.py`. Rewrite `README.md`.

**Interfaces:**
- Consumes: everything above.
- `ui.build_app() -> gr.Blocks`.
- `__main__.py`: `python -m balivoice [--share] [--port 7860]` calls `build_app().queue(default_concurrency_limit=1).launch(share=..., theme=<custom>)`.

**Layout (Indonesian copy):**
- Header: title "BaliVoice", one-line subtitle, and the active-profile dropdown together with a "Profil baru" accordion (name, notes, upload).
- **Tab 1 · Siapkan Data:**
  - consent note;
  - buttons `Potong otomatis` and `Buat draf transkrip`, with progress shown via `gr.Progress`;
  - a used-duration indicator, with a warning when < 5 min;
  - a paginated editor (`@gr.render`, 10 rows per page). Each row has an audio player, a text box (autosave on `.blur`/`.submit`), a `Pakai` checkbox (autosave on `.change`), and a `Jadikan referensi` button;
  - the current reference is shown with its player.
- **Tab 2 · Latih:** the placeholder text only.
- **Tab 3 · Buat Pidato:**
  - project dropdown plus "Proyek baru" (name, text);
  - `Generate semua`;
  - a paginated sentence list (`@gr.render`, 10 per page). Each row has a player, a text box (autosave), `Ulang`, and an `OK` checkbox;
  - a pause slider from 0 to 1.5 s, default 0.4;
  - `Gabungkan`, which leads to the final player and a download;
  - accordion `Pengaturan lanjutan` with `cfg_value` and `inference_timesteps`.
- **Theme:** `gr.themes.Base(primary_hue=<one hue>, font=gr.themes.GoogleFont("Inter"))`, a light theme with a small CSS block: max width 1100px and generous spacing.
- **Errors:** handlers catch `ValueError`/`RuntimeError` and raise `gr.Error(str(e))`.

**Steps:**
- [ ] **Step 1:** Write `tests/test_ui.py`:
  - `test_build_app_constructs` with a temp root;
  - `test_handlers_flow`: call the handler functions directly with fake engine, VAD and ASR to cover create profile → segment → ASR → edit → set reference → new project → generate all → merge, then assert that `final.wav` exists.
- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Implement `ui.py` and `__main__.py`, keeping the handlers as module-level functions so they can be tested.
- [ ] **Step 4:** Run `pytest -v`. Expected: PASS. Then launch locally with `BALIVOICE_ROOT=<scratch> python -m balivoice --port 7860`. Screenshot it with Playwright to check the layout and that there are no console errors.
- [ ] **Step 5:** Write `scripts/setup_colab.sh` (idempotent):
  - `pip install -q -r requirements.txt`;
  - `pip install -q uv`;
  - if `/content/asr-env` is missing: `uv venv /content/asr-env --python 3.12 && uv pip install --python /content/asr-env/bin/python omnilingual-asr`;
  - `apt-get install -y -qq libsndfile1 ffmpeg` only if missing.
- [ ] **Step 6:** Write `BaliVoice.ipynb` with four code cells and short Indonesian markdown above each, per spec §5.1:
  1. `!nvidia-smi` plus a warning if a T4 or no GPU is found.
  2. `drive.mount('/content/drive')` and `os.makedirs(...BaliVoice, exist_ok=True)`.
  3. Clone or pull `https://github.com/gungsatya/voice-changer` into `/content/voice-changer`, check out the branch named in a variable `BRANCH` (default `claude/sleepy-dirac-ipqwp2`), then `!bash scripts/setup_colab.sh`.
  4. `!cd /content/voice-changer && python -m balivoice --share`.
  
  Validate it with `python -c "import json;json.load(open('BaliVoice.ipynb'))"`.
- [ ] **Step 7:** Rewrite `README.md` in Indonesian: an "Open in Colab" link, the three steps, recording and transcript tips (adapted from the old README), and the ethics note. Mark Tahap 2 as coming soon.
- [ ] **Step 8:** Run `pytest -v` (all pass), commit with message "Add Gradio UI, Colab notebook and setup", then push.
