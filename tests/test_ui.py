import numpy as np
import gradio as gr
import pytest
import soundfile as sf

from balivoice import profiles, projects, ui
from helpers import fake_detect, make_wav


class FakeEngine:
    def synthesize(self, text, ref_wav, prompt_text, seed, cfg=2.0, steps=10):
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
