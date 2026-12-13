import numpy as np
import gradio as gr
import pytest
import soundfile as sf

import sys
import time
from pathlib import Path

from balivoice import profiles, projects, training, ui
from helpers import fake_detect, make_wav


class FakeEngine:
    def __init__(self):
        self.calls, self.unloads = [], 0

    def unload(self):
        self.unloads += 1

    def synthesize(self, text, ref_wav, prompt_text, seed, **kw):
        self.calls.append(kw)
        return np.full(24000, 0.1, dtype=np.float32), 48000


def no_progress(*a, **k):
    return None


@pytest.fixture
def fakes(tmp_root, monkeypatch):
    monkeypatch.setattr(ui, "ENGINE", FakeEngine())
    monkeypatch.setattr(ui, "DETECT", fake_detect)
    monkeypatch.setattr(ui, "TRANSCRIBE", lambda files, on_progress: [f"draf {f.stem}" for f in files])


def test_build_app_constructs(fakes):
    assert ui.build_app() is not None


def test_handlers_flow(fakes, tmp_path):
    dd, status = ui.h_create_profile("Bli_Made", "Buleleng", str(make_wav(tmp_path / "p.wav")))
    assert dd["value"] == "Bli_Made" and "Bli_Made" in dd["choices"]
    ui.h_segment("Bli_Made", 0, False, progress=no_progress)
    ui.h_transcribe("Bli_Made", 0, progress=no_progress)
    segs = profiles.load_segments("Bli_Made")
    assert segs[0]["text"].startswith("draf")
    ui.h_save_text("Bli_Made", segs[0]["id"], "Om Swastyastu")
    ui.h_set_use("Bli_Made", segs[1]["id"], False)
    assert profiles.get_info("Bli_Made")["reference_id"] is not None  # auto-suggested after ASR
    ui.h_set_ref("Bli_Made", segs[0]["id"], 0)
    ref_md, ref_audio = ui.reference_view("Bli_Made")
    assert ref_audio.endswith("0001.wav") and "Om Swastyastu" in ref_md

    pdd, _ = ui.h_create_project("pidato1", "Bli_Made", "Om Swastyastu. Rahajeng semeng.")
    assert pdd["value"] == "pidato1"
    ui.h_generate_all("pidato1", 0, progress=no_progress)
    assert all(s["status"] == "generated" for s in projects.load_project("pidato1")["sentences"])
    ui.h_regenerate("pidato1", 1, 0)
    ui.h_set_ok("pidato1", 1, True)
    audio_path, msg = ui.h_merge("pidato1", 0.4)
    assert sf.info(audio_path).samplerate == 48000 and "1 kalimat" in msg


def test_handler_errors_are_gradio_errors(fakes):
    import gradio as gr

    with pytest.raises(gr.Error):
        ui.h_segment(None, 0, False, progress=no_progress)
    with pytest.raises(gr.Error):
        ui.h_create_project("x1", None, "teks")


def test_summaries_without_selection(fakes):
    assert "Pilih" in ui.profile_summary(None)
    assert "Pilih" in ui.project_summary(None)


def test_resegment_needs_confirmation(fakes, tmp_path):
    import gradio as gr

    ui.h_create_profile("P_two", "", str(make_wav(tmp_path / "p.wav")))
    ui.h_segment("P_two", 0, False, progress=no_progress)
    ui.h_transcribe("P_two", 0, progress=no_progress)
    with pytest.raises(gr.Error, match="transkrip"):
        ui.h_segment("P_two", 0, False, progress=no_progress)
    ui.h_segment("P_two", 0, True, progress=no_progress)


def test_gpu_listeners_share_one_queue(fakes):
    demo = ui.build_app()
    fns = {f.name: f for f in demo.fns.values()}
    gpu = [f for name, f in fns.items() if name in ("h_segment", "h_transcribe", "h_generate_all")]
    assert len(gpu) == 3
    assert {f.concurrency_id for f in gpu} == {"gpu"} and all(f.concurrency_limit == 1 for f in gpu)


def _fns_by_name(demo):
    return {f.name: f for f in demo.fns.values()}


def test_long_jobs_show_progress_on_visible_component(fakes):
    # Regression: these listeners only output hidden gr.State, so Gradio had nowhere to draw
    # its progress bar and the button looked dead while ASR/segmentation/generation ran.
    demo = ui.build_app()
    fns = _fns_by_name(demo)
    for name in ("h_segment", "h_transcribe", "h_generate_all"):
        f = fns[name]
        targets = f.show_progress_on or f.outputs
        assert any(not isinstance(t, gr.State) and t.visible for t in targets), name
        assert f.show_progress == "full", name


def test_long_jobs_mark_button_busy_then_restore(fakes):
    demo = ui.build_app()
    busy = {lbl: b for b in demo.blocks.values() if isinstance(b, gr.Button)
            for lbl in [b.value]}
    for label, busy_label in (("Potong otomatis", "Memotong…"),
                              ("Buat draf transkrip", "Mentranskripsi…"),
                              ("Generate semua kalimat", "Membuat suara…")):
        btn = busy[label]
        chain = [f for f in demo.fns.values() if btn in f.outputs]
        upd = [f.fn() for f in chain if f.fn and not f.inputs]
        assert {"value": busy_label, "interactive": False, "__type__": "update"} in upd, label
        assert {"value": label, "interactive": True, "__type__": "update"} in upd, label
        # Gradio 6.33's frontend skips `.then` listeners after an error (only `.failure` fires),
        # so the button must also be restored from a failure listener or it stays busy forever.
        restore_on_fail = [f for f in chain if not f.inputs and f.trigger_only_on_failure
                           and f.fn() == {"value": label, "interactive": True, "__type__": "update"}]
        assert restore_on_fail, label


FAKE_TRAIN = Path(__file__).with_name("fake_train.py")


@pytest.fixture
def trainable(fakes, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "TRAIN_CMD", lambda cfg: [sys.executable, str(FAKE_TRAIN), "--config_path", str(cfg)])
    monkeypatch.setattr(training, "PRETRAINED", lambda: "/fake/VoxCPM2")
    monkeypatch.setattr(training, "HAS_GPU", lambda: True)
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.01")
    profiles.create_profile("Bli_Made", make_wav(tmp_path / "p.wav", 5), "")
    segs = [{"id": i, "file": f"{i:04d}.wav", "start": 0.0, "end": 9.0, "duration": 9.0,
             "asr_text": "", "text": f"kalimat {i}", "use": True} for i in range(1, 26)]
    profiles.save_segments("Bli_Made", segs)
    profiles.set_reference("Bli_Made", 1)
    yield "Bli_Made"
    if (act := training.active_run()):
        training.stop_run(*act)


def _until_done(profile, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        view = ui.train_view(profile)
        if "berjalan" not in view[0]:
            return view
        time.sleep(0.05)
    raise AssertionError(view[0])


def test_train_handlers_flow(trainable):
    prof = trainable
    md, log, table, timer, stop_b, resume_b = ui.h_train_start(prof, 20, 10, 1e-4, 32, progress=no_progress)
    assert ui.ENGINE.unloads == 1
    assert "run_001" in md and timer["active"] is True and stop_b["interactive"] is True
    md, log, table, timer, stop_b, resume_b = _until_done(prof)
    assert "selesai" in md and "20 / 20" in md and timer["active"] is False
    assert resume_b["interactive"] is False and stop_b["interactive"] is False
    assert table[0][:3] == ["run_001", "selesai", "20 / 20"]
    assert any("[train] step 19" in line for line in log.splitlines())

    ui.h_create_project("pidato1", prof, "Om Swastyastu. Rahajeng semeng.")
    lora_cb, ckpt_dd = ui.lora_view("pidato1")
    assert lora_cb["interactive"] is True and lora_cb["value"] is True  # on by default once trained (spec §5.5)
    assert ckpt_dd["choices"] == ["run_001/step_0000020", "run_001/step_0000010"]
    ui.h_lora_settings("pidato1", True, "run_001/step_0000010")
    p = projects.load_project("pidato1")
    assert p["lora"] is True and p["checkpoint"] == "run_001/step_0000010"
    ui.h_generate_all("pidato1", 0, progress=no_progress)
    assert ui.ENGINE.calls[-1]["lora_path"] == training.run_dir(prof, "run_001") / "step_0000010"


def test_train_stop_and_resume_handlers(trainable, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.03")
    ui.h_train_start(trainable, 300, 100, 1e-4, 32, progress=no_progress)
    time.sleep(1.0)
    md, *_, stop_b, resume_b = ui.h_train_stop(trainable)  # waits for the checkpoint save, no stale "berjalan"
    assert "dihentikan" in md and resume_b["interactive"] is True and stop_b["interactive"] is False
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.002")
    md, *_ = ui.h_train_resume(trainable, progress=no_progress)
    assert "berjalan" in md
    assert "selesai" in _until_done(trainable)[0]


def test_train_start_refused_with_little_data(trainable):
    profiles.save_segments(trainable, profiles.load_segments(trainable)[:5])
    with pytest.raises(gr.Error, match="terlalu sedikit"):
        ui.h_train_start(trainable, 20, 10, 1e-4, 32, progress=no_progress)
    assert "minimal 20 segmen" in ui.train_data_summary(trainable)


def test_asr_refused_while_training(fakes, monkeypatch, tmp_path):
    ui.h_create_profile("Bli_Made", "", str(make_wav(tmp_path / "p.wav")))
    ui.h_segment("Bli_Made", 0, False, progress=no_progress)
    monkeypatch.setattr(training, "active_run", lambda: ("Bli_Made", "run_001"))
    with pytest.raises(gr.Error, match="Pelatihan sedang berjalan"):
        ui.h_transcribe("Bli_Made", 0, progress=no_progress)
    with pytest.raises(gr.Error, match="Pelatihan sedang berjalan"):
        ui.h_segment("Bli_Made", 0, True, progress=no_progress)


def test_lora_view_without_checkpoints_forces_off(trainable):
    ui.h_create_project("pidato1", trainable, "Om Swastyastu.")
    projects.update_settings("pidato1", lora=True)
    lora_cb, ckpt_dd = ui.lora_view("pidato1")
    assert lora_cb["interactive"] is False and lora_cb["value"] is False
    assert "Belum ada checkpoint" in lora_cb["info"]
    assert projects.load_project("pidato1")["lora"] is False


def test_resume_button_not_reenabled_after_success(fakes):
    demo = ui.build_app()
    btn = next(b for b in demo.blocks.values() if isinstance(b, gr.Button) and b.value == "Lanjutkan run terakhir")
    chain = [f for f in demo.fns.values() if btn in f.outputs and not f.inputs]
    enable = [f for f in chain if f.fn().get("interactive") is True]
    assert enable and all(f.trigger_only_on_failure for f in enable)


def test_delete_run_needs_confirmation(trainable):
    ui.h_train_start(trainable, 20, 10, 1e-4, 32, progress=no_progress)
    _until_done(trainable)
    with pytest.raises(gr.Error, match="Centang"):
        ui.h_delete_run(trainable, "run_001", False)
    out = ui.h_delete_run(trainable, "run_001", True)
    assert training.list_runs(trainable) == [] and "Belum ada run" in out[0]


def test_resume_disabled_without_latest(trainable):
    d = training.run_dir(trainable, "run_001")
    d.mkdir(parents=True)
    from balivoice import storage
    storage.write_json(d / "run.json", {"run": "run_001", "status": "stopped", "pid": None, "num_iters": 50})
    *_, resume_b = ui.train_view(trainable)
    assert resume_b["interactive"] is False


def test_drive_errors_are_friendly(fakes, monkeypatch):
    def broken(*a, **k):
        raise OSError(107, "Transport endpoint is not connected")

    monkeypatch.setattr(profiles, "update_segment", broken)
    with pytest.raises(gr.Error, match="Google Drive tidak bisa dibaca/ditulis.*Transport endpoint"):
        ui.h_save_text("Bli_Made", 1, "teks")


def test_non_drive_oserrors_are_not_blamed_on_drive(fakes, monkeypatch):
    # e.g. huggingface_hub HTTP/connection errors and a missing ffmpeg are all OSError subclasses
    for err in (ConnectionResetError(104, "Connection reset by peer"),
                FileNotFoundError(2, "No such file or directory", "ffmpeg")):
        def broken(*a, err=err, **k):
            raise err

        monkeypatch.setattr(profiles, "update_segment", broken)
        with pytest.raises(gr.Error) as e:
            ui.h_save_text("Bli_Made", 1, "teks")
        assert "Google Drive" not in str(e.value) and "Gagal" in str(e.value)


def test_oserror_on_a_drive_path_is_a_drive_error(fakes, monkeypatch, tmp_root):
    def broken(*a, **k):
        raise PermissionError(13, "Permission denied", str(tmp_root / "profiles" / "x" / "segments.json"))

    monkeypatch.setattr(profiles, "update_segment", broken)
    with pytest.raises(gr.Error, match="Google Drive"):
        ui.h_save_text("Bli_Made", 1, "teks")


def test_project_summary_next_steps(trainable):
    ui.h_create_project("pidato1", trainable, "Om Swastyastu. Suksma.")
    md = ui.project_summary("pidato1")
    assert "Belum ada checkpoint" in md and "Generate semua kalimat" in md
    ui.h_generate_all("pidato1", 0, progress=no_progress)
    assert "centang **OK**" in ui.project_summary("pidato1")
    ui.h_set_ok("pidato1", 1, True)
    ui.h_set_ok("pidato1", 2, True)
    assert "Semua kalimat OK" in ui.project_summary("pidato1")
    assert "Latih (run baru)" in ui.train_data_summary(trainable)  # enough data, no run yet


def test_launch_auth_from_password(monkeypatch):
    seen = {}

    class FakeApp:
        def queue(self, **k):
            return self

        def launch(self, **k):
            seen.update(k)

    monkeypatch.setattr(ui, "build_app", lambda: FakeApp())
    ui.launch(password="rahasia")
    assert seen["auth"] == ("bali", "rahasia")
    ui.launch()
    assert seen["auth"] is None
    from balivoice import __main__ as cli
    monkeypatch.setenv("BALIVOICE_PASSWORD", "dariEnv")
    monkeypatch.setattr(sys, "argv", ["balivoice"])
    cli.main()
    assert seen["auth"] == ("bali", "dariEnv")


def test_use_toggle_refreshes_summary_wiring(fakes, tmp_path):
    ui.h_create_profile("Bli_Made", "", str(make_wav(tmp_path / "p.wav")))
    ui.h_segment("Bli_Made", 0, False, progress=no_progress)
    ui.h_transcribe("Bli_Made", 0, progress=no_progress)
    demo = ui.build_app()
    # the per-row listeners live inside @gr.render; the shared refresh helper must exist and be wired
    fns = {f.name for f in demo.fns.values()}
    assert "refresh_profile_panels" in fns
    md, ref_md, ref_audio = ui.refresh_profile_panels("Bli_Made")
    assert "Bli_Made" in md and ref_audio


def test_deleting_run_used_by_project_falls_back(trainable):
    ui.h_train_start(trainable, 20, 10, 1e-4, 32, progress=no_progress)
    _until_done(trainable)
    ui.h_train_start(trainable, 20, 10, 1e-4, 32, progress=no_progress)
    _until_done(trainable)
    ui.h_create_project("pidato1", trainable, "Om Swastyastu.")
    ui.h_lora_settings("pidato1", True, "run_002/step_0000020")
    ui.h_delete_run(trainable, "run_002", True)
    with pytest.raises(gr.Error, match="tidak ditemukan"):  # stale path: clear error, no crash
        ui.h_generate_all("pidato1", 0, progress=no_progress)
    lora_cb, ckpt_dd = ui.lora_view("pidato1")  # opening the project in tab 3
    assert ckpt_dd["value"] == "run_001/step_0000020" and lora_cb["value"] is True
    ui.h_delete_run(trainable, "run_001", True)
    lora_cb, _ = ui.lora_view("pidato1")
    assert lora_cb["value"] is False and projects.load_project("pidato1")["lora"] is False


def test_row_edits_return_fresh_panels(fakes, tmp_path):
    # per-row listeners inside @gr.render write straight to these panels; the handlers return them
    ui.h_create_profile("Bli_Made", "", str(make_wav(tmp_path / "p.wav")))
    ui.h_segment("Bli_Made", 0, False, progress=no_progress)
    ui.h_transcribe("Bli_Made", 0, progress=no_progress)
    segs = profiles.load_segments("Bli_Made")
    before = ui.profile_summary("Bli_Made")
    md, ref_md, ref_audio = ui.h_set_use("Bli_Made", segs[0]["id"], False)
    assert md == ui.profile_summary("Bli_Made") != before
    md, _, _ = ui.h_save_text("Bli_Made", segs[1]["id"], "")
    assert md == ui.profile_summary("Bli_Made")
    assert ref_audio is not None or ref_md


def _two_profiles(tmp_path):
    for name in ("Bli_Made", "Bli_Ketut"):
        ui.h_create_profile(name, "", str(make_wav(tmp_path / f"{name}.wav")))
        ui.h_segment(name, 0, False, progress=no_progress)
        ui.h_transcribe(name, 0, progress=no_progress)


def test_new_project_uses_profile_chosen_in_tab3(fakes, tmp_path):
    _two_profiles(tmp_path)
    demo = ui.build_app()
    create = _fns_by_name(demo)["h_create_project"]
    labels = [getattr(c, "label", None) for c in create.inputs]
    # the project's voice is picked next to the text, not taken from "Profil suara aktif" at the top
    assert "Profil suara" in labels and "Profil suara aktif" not in labels
    ui.h_create_project("pidato1", "Bli_Ketut", "Om Swastyastu.")
    assert projects.load_project("pidato1")["profile"] == "Bli_Ketut"


def test_switch_profile_of_existing_project(fakes, tmp_path):
    _two_profiles(tmp_path)
    ui.h_create_project("pidato1", "Bli_Made", "Om Swastyastu. Rahajeng semeng.")
    ui.h_generate_all("pidato1", 0, progress=no_progress)
    dd = ui.project_profile_view("pidato1")
    assert dd["value"] == "Bli_Made" and set(dd["choices"]) == {"Bli_Made", "Bli_Ketut"} and dd["interactive"]
    md, lora_cb, ckpt_dd, tick = ui.h_set_project_profile("pidato1", "Bli_Ketut", 3)
    assert "profil Bli_Ketut" in md and tick == 4
    assert lora_cb["value"] is False and ckpt_dd["choices"] == []
    assert all(s["status"] == "pending" for s in projects.load_project("pidato1")["sentences"])
    assert ui.project_profile_view(None)["interactive"] is False
    demo = ui.build_app()
    assert "h_set_project_profile" in _fns_by_name(demo)
