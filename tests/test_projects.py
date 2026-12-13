import json

import numpy as np
import pytest
import soundfile as sf

from balivoice import profiles, projects, storage, training
from balivoice.text_split import split_sentences
from helpers import fake_detect, make_wav


class FakeEngine:
    def __init__(self):
        self.calls = []

    def synthesize(self, text, ref_wav, prompt_text, seed, **kw):
        self.calls.append(dict(text=text, ref_wav=ref_wav, prompt_text=prompt_text, seed=seed, **kw))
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


def _ckpt(profile, run, step, r=32):
    d = storage.profile_dir(profile) / "lora" / run / f"step_{step:07d}"
    d.mkdir(parents=True)
    (d / "lora_weights.safetensors").write_bytes(b"w")
    (d / "training_state.json").write_text(json.dumps({"step": step}))
    (d / "lora_config.json").write_text(json.dumps({"base_model": "/x", "lora_config": {
        "enable_lm": True, "enable_dit": True, "enable_proj": False, "r": r, "alpha": r, "dropout": 0.0}}))
    return d


def test_generate_with_lora_passes_checkpoint(proj, ready_profile):
    d = _ckpt(ready_profile, "run_001", 100)
    eng = FakeEngine()
    projects.generate_sentence(proj, 1, eng)
    assert eng.calls[-1]["lora_path"] is None
    p = projects.update_settings(proj, lora=True, checkpoint="run_001/step_0000100")
    assert p["lora"] is True and p["checkpoint"] == "run_001/step_0000100"
    projects.generate_sentence(proj, 1, eng)
    assert eng.calls[-1]["lora_path"] == d
    projects.update_settings(proj, lora=False)
    projects.generate_sentence(proj, 1, eng)
    assert eng.calls[-1]["lora_path"] is None
    assert projects.load_project(proj)["checkpoint"] == "run_001/step_0000100"


def test_new_project_defaults_lora_off(proj):
    p = projects.load_project(proj)
    assert p["lora"] is False and p["checkpoint"] is None


def test_generate_lora_without_checkpoint_errors(proj):
    projects.update_settings(proj, lora=True)
    with pytest.raises(ValueError, match="Belum ada checkpoint LoRA"):
        projects.generate_sentence(proj, 1, FakeEngine())
    projects.update_settings(proj, checkpoint="run_009/step_0000100")
    with pytest.raises(ValueError, match="tidak ditemukan"):
        projects.generate_sentence(proj, 1, FakeEngine())


def test_generate_refused_while_training(proj, monkeypatch):
    monkeypatch.setattr(training, "active_run", lambda: ("Bli_Made", "run_001"))
    eng = FakeEngine()
    with pytest.raises(ValueError, match="Pelatihan sedang berjalan"):
        projects.generate_sentence(proj, 1, eng)
    with pytest.raises(ValueError, match="Pelatihan sedang berjalan"):
        projects.generate_missing(proj, eng, lambda d, t: None)
    assert eng.calls == []


def test_engine_reloads_on_lora_config_change(monkeypatch, tmp_root, tmp_path):
    import sys
    import types

    from balivoice import tts

    log = []

    class FakeModel:
        tts_model = types.SimpleNamespace(sample_rate=48000)

        def __init__(self, lora_config):
            self.lora_config = lora_config

        def generate(self, **kw):
            return np.zeros(480, dtype=np.float32)

        def load_lora(self, path):
            log.append(("load_lora", path))
            return (["a.lora_A"], [])

        def set_lora_enabled(self, on):
            log.append(("enabled", on))

    def from_pretrained(model_id, **kw):
        log.append(("from_pretrained", kw.get("lora_config")))
        return FakeModel(kw.get("lora_config"))

    class LoRAConfig(dict):
        def __init__(self, **kw):
            super().__init__(kw)

    voxcpm = types.SimpleNamespace(VoxCPM=types.SimpleNamespace(from_pretrained=from_pretrained))
    monkeypatch.setitem(sys.modules, "voxcpm", voxcpm)
    monkeypatch.setitem(sys.modules, "voxcpm.model", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "voxcpm.model.voxcpm2", types.SimpleNamespace(LoRAConfig=LoRAConfig))

    profiles.create_profile("Pr", make_wav(tmp_path / "p.wav"))
    a, b, c = _ckpt("Pr", "run_001", 100), _ckpt("Pr", "run_001", 200), _ckpt("Pr", "run_002", 100, r=16)
    eng = tts.Engine()
    ref = tmp_path / "ref.wav"
    eng.synthesize("x", ref, "y", seed=1, lora_path=a)
    eng.synthesize("x", ref, "y", seed=1, lora_path=a)
    eng.synthesize("x", ref, "y", seed=1, lora_path=b)
    loads = [e for e in log if e[0] == "from_pretrained"]
    assert len(loads) == 1 and loads[0][1]["r"] == 32
    assert [e for e in log if e[0] == "load_lora"] == [("load_lora", str(a)), ("load_lora", str(b))]
    eng.synthesize("x", ref, "y", seed=1, lora_path=c)
    loads = [e for e in log if e[0] == "from_pretrained"]
    assert len(loads) == 2 and loads[1][1]["r"] == 16
    assert log[-2:] == [("load_lora", str(c)), ("enabled", True)]
    eng.synthesize("x", ref, "y", seed=1, lora_path=None)
    assert log[-1] == ("enabled", False)
    assert len([e for e in log if e[0] == "from_pretrained"]) == 2


def test_engine_rejects_lora_that_loads_nothing(monkeypatch, tmp_root, tmp_path):
    import sys
    import types

    from balivoice import tts

    class FakeModel:
        tts_model = types.SimpleNamespace(sample_rate=48000)

        def load_lora(self, path):
            return ([], ["x.lora_A", "x.lora_B"])

        def set_lora_enabled(self, on):
            pass

    monkeypatch.setitem(sys.modules, "voxcpm",
                        types.SimpleNamespace(VoxCPM=types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeModel())))
    monkeypatch.setitem(sys.modules, "voxcpm.model", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "voxcpm.model.voxcpm2", types.SimpleNamespace(LoRAConfig=lambda **k: k))
    profiles.create_profile("Pr", make_wav(tmp_path / "p.wav"))
    with pytest.raises(RuntimeError, match="tidak cocok"):
        tts.Engine().synthesize("x", tmp_path / "r.wav", "y", seed=1, lora_path=_ckpt("Pr", "run_001", 100))


def test_new_project_uses_lora_when_checkpoints_exist(ready_profile):
    _ckpt(ready_profile, "run_001", 100)
    p = projects.create_project("pidato2", ready_profile, "Om Swastyastu.")
    assert p["lora"] is True and p["checkpoint"] == "run_001/step_0000100"


def test_engine_unload_resets_compiled_graphs(monkeypatch):
    import sys
    import types

    from balivoice import tts

    resets = []
    fake_torch = types.SimpleNamespace(_dynamo=types.SimpleNamespace(reset=lambda: resets.append(1)),
                                       cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    eng = tts.Engine()
    eng._model = object()
    eng.unload()
    assert resets == [1] and eng._model is None


def test_split_attaches_punctuation_only_pieces():
    assert split_sentences("Om Swastyastu. ... Suksma!\n—\n\"") == ["Om Swastyastu. ...", "Suksma! — \""]
    assert split_sentences("... Rahajeng semeng.") == ["Rahajeng semeng."]
    assert split_sentences("Ada 2 kalimat. 3.") == ["Ada 2 kalimat.", "3."]  # digits are speakable


def _second_profile(tmp_path, name="Bli_Ketut"):
    profiles.create_profile(name, make_wav(tmp_path / "q.wav"))
    profiles.run_segmentation(name, detect=fake_detect)
    profiles.apply_asr(name, {s["id"]: f"teks {s['id']}" for s in profiles.load_segments(name)})
    profiles.set_reference(name, profiles.suggest_reference(name))
    return name


def test_set_profile_switches_voice_and_lora(proj, tmp_path):
    other = _second_profile(tmp_path)
    _ckpt(other, "run_001", 100)
    eng = FakeEngine()
    projects.generate_sentence(proj, 1, eng)
    projects.update_sentence(proj, 1, ok=True)
    p = projects.set_profile(proj, other)
    assert p["profile"] == other and projects.load_project(proj)["profile"] == other
    # audio made with the old voice must be redone; LoRA follows the new profile
    assert all(s["status"] == "pending" for s in p["sentences"])
    assert p["lora"] is True and p["checkpoint"] == "run_001/step_0000100"
    projects.generate_sentence(proj, 1, eng)
    assert eng.calls[-1]["ref_wav"] == profiles.get_reference(other)[0]


def test_set_profile_same_or_unknown(proj):
    projects.generate_sentence(proj, 1, FakeEngine())
    p = projects.set_profile(proj, "Bli_Made")  # unchanged: keep the work
    assert p["sentences"][0]["status"] == "generated"
    with pytest.raises(ValueError):
        projects.set_profile(proj, "Tidak_Ada")
    assert projects.load_project(proj)["profile"] == "Bli_Made"


def test_set_profile_without_checkpoints_turns_lora_off(proj, tmp_path, ready_profile):
    _ckpt(ready_profile, "run_001", 100)
    projects.update_settings(proj, lora=True, checkpoint="run_001/step_0000100")
    p = projects.set_profile(proj, _second_profile(tmp_path))
    assert p["lora"] is False and p["checkpoint"] is None
