import numpy as np
import pytest
import soundfile as sf

from balivoice import audio, storage


@pytest.mark.parametrize("bad", ["../x", "a", "", "a b", "x/y"])
def test_invalid_names_rejected(tmp_root, bad):
    with pytest.raises(ValueError):
        storage.profile_dir(bad)
    with pytest.raises(ValueError):
        storage.project_dir(bad)


def test_valid_name_under_root(tmp_root):
    assert storage.profile_dir("Bli_Made") == tmp_root / "profiles" / "Bli_Made"
    assert storage.project_dir("pidato-1") == tmp_root / "projects" / "pidato-1"


def test_write_json_atomic(tmp_root):
    p = tmp_root / "a" / "b.json"
    storage.write_json(p, {"teks": "Om Swastyastu", "n": 1})
    assert storage.read_json(p) == {"teks": "Om Swastyastu", "n": 1}
    assert not list(p.parent.glob("*.tmp"))
    assert storage.read_json(tmp_root / "missing.json", default=[]) == []


def test_list_names(tmp_root):
    (storage.profile_dir("B_two")).mkdir(parents=True)
    (storage.profile_dir("A_one")).mkdir(parents=True)
    assert storage.list_names("profiles") == ["A_one", "B_two"]
    assert storage.list_names("projects") == []


def test_load_audio_converts_stereo_44k(tmp_path):
    t = np.linspace(0, 2, 88200, endpoint=False)
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)], axis=1) * 0.3
    p = tmp_path / "in.wav"
    sf.write(p, stereo, 44100)
    y = audio.load_audio(p, 16000)
    assert y.ndim == 1 and y.dtype == np.float32
    assert abs(len(y) - 32000) <= 160


def test_load_audio_bad_file(tmp_path):
    p = tmp_path / "x.wav"
    p.write_text("not audio")
    with pytest.raises(ValueError):
        audio.load_audio(p, 16000)


def test_peak_normalize():
    y = audio.peak_normalize(np.array([0.1, -0.5, 0.2], dtype=np.float32))
    assert np.isclose(np.max(np.abs(y)), 0.95)
    assert not np.any(audio.peak_normalize(np.zeros(10, dtype=np.float32)))


def test_concat_with_pauses():
    sr = 48000
    a, b = np.ones(sr, dtype=np.float32), np.ones(sr, dtype=np.float32)
    y = audio.concat_with_pauses([a, b], sr, pause_s=0.4, fade_ms=10)
    assert len(y) == int(2.4 * sr)
    assert not np.any(y[sr : sr + int(0.4 * sr)])
    assert y[0] == 0.0 and y[sr // 2] == 1.0  # fade-in at start, untouched middle


def test_write_wav_pcm16(tmp_path):
    p = tmp_path / "o" / "x.wav"
    audio.write_wav(p, np.zeros(1600, dtype=np.float32), 16000)
    info = sf.info(p)
    assert info.samplerate == 16000 and info.subtype == "PCM_16"
