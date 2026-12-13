import pytest

from balivoice import profiles, storage
from helpers import fake_detect, make_wav


@pytest.fixture
def prof(tmp_root, tmp_path):
    profiles.create_profile("Bli_Made", make_wav(tmp_path / "pidato.wav"), "Logat Buleleng")
    profiles.run_segmentation("Bli_Made", detect=fake_detect)
    return "Bli_Made"


def test_create_profile_writes_files(tmp_root, tmp_path):
    meta = profiles.create_profile("Bli_Made", make_wav(tmp_path / "a.mp3.wav"), "catatan")
    d = storage.profile_dir("Bli_Made")
    assert (d / "source.wav").is_file() and meta["notes"] == "catatan" and meta["stage"] == "created"
    assert profiles.list_profiles() == ["Bli_Made"]


def test_create_duplicate_rejected(prof, tmp_path):
    with pytest.raises(ValueError, match="sudah ada"):
        profiles.create_profile("Bli_Made", make_wav(tmp_path / "b.wav"))


def test_create_bad_audio_leaves_nothing(tmp_root, tmp_path):
    bad = tmp_path / "x.wav"
    bad.write_text("nope")
    with pytest.raises(ValueError):
        profiles.create_profile("Rusak", bad)
    assert profiles.list_profiles() == []


def test_segmentation_defaults(prof):
    segs = profiles.load_segments(prof)
    assert segs and all(s["use"] and s["text"] == "" and s["asr_text"] == "" for s in segs)
    assert profiles.get_info(prof)["stage"] == "segmented"


def test_profile_roundtrip_from_disk(prof):
    profiles.update_segment(prof, 1, text="Om Swastyastu")
    profiles.update_segment(prof, 2, text="Rahajeng semeng", use=False)
    segs = {s["id"]: s for s in profiles.load_segments(prof)}
    assert segs[1]["text"] == "Om Swastyastu" and segs[1]["use"]
    assert segs[2]["text"] == "Rahajeng semeng" and not segs[2]["use"]


def test_empty_text_unuses(prof):
    profiles.update_segment(prof, 1, text="isi")
    seg = profiles.update_segment(prof, 1, text="   ")
    assert seg["text"] == "" and seg["use"] is False


def test_use_without_text_refused(prof):
    with pytest.raises(ValueError):
        profiles.update_segment(prof, 1, use=True)


def test_unknown_segment(prof):
    with pytest.raises(ValueError):
        profiles.update_segment(prof, 999, text="x")


def test_apply_asr_keeps_user_edits(prof):
    profiles.update_segment(prof, 1, text="koreksi tiang")
    profiles.apply_asr(prof, {1: "draf satu", 2: "draf dua"})
    segs = {s["id"]: s for s in profiles.load_segments(prof)}
    assert segs[1]["text"] == "koreksi tiang" and segs[1]["asr_text"] == "draf satu"
    assert segs[2]["text"] == "draf dua"
    assert profiles.get_info(prof)["stage"] == "transcribed"


def test_used_duration(prof):
    profiles.apply_asr(prof, {s["id"]: "teks" for s in profiles.load_segments(prof)})
    total = sum(s["duration"] for s in profiles.load_segments(prof))
    assert abs(profiles.used_duration(prof) - total) < 1e-6
    profiles.update_segment(prof, 1, use=False)
    assert profiles.used_duration(prof) < total


def test_suggest_reference_prefers_10s(prof):
    profiles.apply_asr(prof, {s["id"]: "teks" for s in profiles.load_segments(prof)})
    segs = profiles.load_segments(prof)
    best = min((s for s in segs if 5 <= s["duration"] <= 15), key=lambda s: abs(s["duration"] - 10))
    assert profiles.suggest_reference(prof) == best["id"]


def test_suggest_reference_none_without_text(prof):
    assert profiles.suggest_reference(prof) is None


def test_get_reference_errors_when_unused(prof):
    with pytest.raises(ValueError, match="Klip referensi"):
        profiles.get_reference(prof)
    profiles.update_segment(prof, 1, text="Om Swastyastu")
    profiles.set_reference(prof, 1)
    path, text = profiles.get_reference(prof)
    assert path.is_file() and text == "Om Swastyastu"
    profiles.update_segment(prof, 1, use=False)
    with pytest.raises(ValueError, match="Klip referensi"):
        profiles.get_reference(prof)


def test_concurrent_updates_lose_nothing(prof):
    import threading

    ids = [s["id"] for s in profiles.load_segments(prof)]
    barrier = threading.Barrier(len(ids))

    def edit(i):
        barrier.wait()
        profiles.update_segment(prof, i, text=f"teks {i}")

    ts = [threading.Thread(target=edit, args=(i,)) for i in ids]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert [s["text"] for s in profiles.load_segments(prof)] == [f"teks {i}" for i in ids]


def test_resegment_refuses_when_transcripts_exist(prof):
    profiles.update_segment(prof, 1, text="sudah dikoreksi")
    with pytest.raises(ValueError, match="transkrip"):
        profiles.run_segmentation(prof, detect=fake_detect)
    assert profiles.load_segments(prof)[0]["text"] == "sudah dikoreksi"
    profiles.run_segmentation(prof, detect=fake_detect, force=True)
    assert profiles.load_segments(prof)[0]["text"] == ""
    assert list(storage.profile_dir(prof).glob("segments.backup-*.json"))
