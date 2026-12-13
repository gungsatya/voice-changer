import numpy as np
import pytest
import soundfile as sf

from balivoice import profiles, projects, storage
from balivoice.text_split import split_sentences
from helpers import fake_detect, make_wav


class FakeEngine:
    def __init__(self):
        self.calls = []

    def synthesize(self, text, ref_wav, prompt_text, seed, cfg=2.0, steps=10):
        self.calls.append(dict(text=text, ref_wav=ref_wav, prompt_text=prompt_text, seed=seed, cfg=cfg, steps=steps))
        sr = 48000
        return (0.3 * np.sin(np.linspace(0, 400, sr // 2))).astype(np.float32), sr


TEXT = "Om Swastyastu. Rahajeng semeng!\n\nSuksma?"


def test_split_basic():
    assert split_sentences(TEXT) == ["Om Swastyastu.", "Rahajeng semeng!", "Suksma?"]


def test_split_long_without_periods():
    text = ", ".join(["titiang jagi ngaturang pangastungkara" for _ in range(12)])  # ~450 chars
    parts = split_sentences(text)
    assert len(parts) > 1 and all(0 < len(p) <= 200 for p in parts)
    assert " ".join(parts).replace(" ", "") == text.replace(" ", "")


def test_split_empty():
    assert split_sentences("  \n\n ") == []


@pytest.fixture
def ready_profile(tmp_root, tmp_path):
    profiles.create_profile("Bli_Made", make_wav(tmp_path / "p.wav"))
    profiles.run_segmentation("Bli_Made", detect=fake_detect)
    profiles.apply_asr("Bli_Made", {s["id"]: f"teks {s['id']}" for s in profiles.load_segments("Bli_Made")})
    profiles.set_reference("Bli_Made", profiles.suggest_reference("Bli_Made"))
    return "Bli_Made"


@pytest.fixture
def proj(ready_profile):
    projects.create_project("pidato1", ready_profile, TEXT)
    return "pidato1"


def test_create_project(proj):
    p = projects.load_project(proj)
    assert [s["text"] for s in p["sentences"]] == split_sentences(TEXT)
    assert all(s["status"] == "pending" for s in p["sentences"])
    assert p["pause_s"] == 0.4 and p["cfg"] == 2.0 and p["steps"] == 10
    assert projects.list_projects() == ["pidato1"]


def test_create_project_rejects_empty_and_duplicate(ready_profile, proj):
    with pytest.raises(ValueError):
        projects.create_project("kosong", ready_profile, "   ")
    with pytest.raises(ValueError, match="sudah ada"):
        projects.create_project(proj, ready_profile, TEXT)


def test_generate_sentence_uses_reference(proj):
    eng = FakeEngine()
    s = projects.generate_sentence(proj, 1, eng)
    ref_path, ref_text = profiles.get_reference("Bli_Made")
    assert eng.calls[0]["ref_wav"] == ref_path and eng.calls[0]["prompt_text"] == ref_text
    assert s["status"] == "generated" and (storage.project_dir(proj) / s["file"]).is_file()


def test_generate_missing_skips_done(proj):
    eng = FakeEngine()
    projects.generate_sentence(proj, 1, eng)
    progress = []
    n = projects.generate_missing(proj, eng, on_progress=lambda d, t: progress.append((d, t)))
    assert n == 2 and len(eng.calls) == 3 and progress[-1] == (2, 2)
    assert projects.generate_missing(proj, eng, on_progress=lambda d, t: None) == 0


def test_regenerate_changes_seed(proj):
    eng = FakeEngine()
    a = projects.generate_sentence(proj, 1, eng)["seed"]
    b = projects.generate_sentence(proj, 1, eng)["seed"]
    assert a != b


def test_edit_text_resets_status(proj):
    eng = FakeEngine()
    projects.generate_sentence(proj, 1, eng)
    projects.update_sentence(proj, 1, ok=True)
    assert projects.load_project(proj)["sentences"][0]["status"] == "ok"
    s = projects.update_sentence(proj, 1, text="Om Swastyastu, ida dane.")
    assert s["status"] == "pending" and s["text"] == "Om Swastyastu, ida dane."


def test_ok_requires_audio(proj):
    with pytest.raises(ValueError):
        projects.update_sentence(proj, 1, ok=True)


def test_merge_length_and_warning(proj):
    eng = FakeEngine()
    projects.generate_missing(proj, eng, on_progress=lambda d, t: None)
    projects.update_sentence(proj, 1, ok=True)
    path, not_ok = projects.merge(proj, pause_s=0.5)
    info = sf.info(path)
    assert path.name == "final.wav" and info.samplerate == 48000
    assert abs(info.duration - (3 * 0.5 + 2 * 0.5)) < 0.01
    assert not_ok == 2 and projects.load_project(proj)["pause_s"] == 0.5


def test_merge_requires_all_files(proj):
    projects.generate_sentence(proj, 1, FakeEngine())
    with pytest.raises(ValueError, match="belum"):
        projects.merge(proj, pause_s=0.4)


def test_generate_without_reference_errors(tmp_root, tmp_path):
    profiles.create_profile("Tanpa_Ref", make_wav(tmp_path / "p.wav"))
    profiles.run_segmentation("Tanpa_Ref", detect=fake_detect)
    projects.create_project("p2", "Tanpa_Ref", TEXT)
    with pytest.raises(ValueError, match="Klip referensi"):
        projects.generate_sentence("p2", 1, FakeEngine())


def test_tts_engine_with_fake_voxcpm(monkeypatch, tmp_path):
    import sys
    import types

    from balivoice import tts

    calls = []

    class FakeModel:
        tts_model = types.SimpleNamespace(sample_rate=48000)

        def generate(self, **kw):
            calls.append(kw)
            return np.zeros(4800, dtype=np.float32)

    fake = types.SimpleNamespace(VoxCPM=types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeModel()))
    monkeypatch.setitem(sys.modules, "voxcpm", fake)
    eng = tts.Engine()
    wav, sr = eng.synthesize("Suksma", tmp_path / "ref.wav", "Om", seed=7)
    kw = calls[0]
    assert sr == 48000 and kw["text"] == "Suksma" and kw["prompt_text"] == "Om"
    assert kw["prompt_wav_path"] == kw["reference_wav_path"] == str(tmp_path / "ref.wav")
    assert kw["cfg_value"] == 2.0 and kw["inference_timesteps"] == 10


def test_concurrent_sentence_updates(proj):
    import threading

    eng = FakeEngine()
    projects.generate_missing(proj, eng, on_progress=lambda d, t: None)
    barrier = threading.Barrier(3)

    def ok(i):
        barrier.wait()
        projects.update_sentence(proj, i, ok=True)

    ts = [threading.Thread(target=ok, args=(i,)) for i in (1, 2, 3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert [s["status"] for s in projects.load_project(proj)["sentences"]] == ["ok"] * 3


def test_whitespace_only_edit_keeps_status(proj):
    projects.generate_sentence(proj, 1, FakeEngine())
    projects.update_sentence(proj, 1, ok=True)
    s = projects.update_sentence(proj, 1, text="  Om   Swastyastu. ")
    assert s["status"] == "ok"


def test_text_edited_during_generation_stays_pending(proj):
    class EditingEngine(FakeEngine):
        def synthesize(self, *a, **k):
            projects.update_sentence(proj, 1, text="Teks baru.")
            return super().synthesize(*a, **k)

    s = projects.generate_sentence(proj, 1, EditingEngine())
    assert s["status"] == "pending" and s["text"] == "Teks baru."
