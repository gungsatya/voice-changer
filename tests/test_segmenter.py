import numpy as np
import soundfile as sf

from balivoice import segmenter


def _check(segs, total, lo=3.0, hi=15.0):
    assert segs
    prev_end = 0.0
    for s, e in segs:
        assert lo - 1e-6 <= e - s <= hi + 1e-6, (s, e)
        assert s >= prev_end - 1e-6 and e <= total + 1e-6
        prev_end = e


def test_plan_merges_short_regions():
    speech = [(t, t + 1.5) for t in np.arange(0, 60, 2.0)]
    segs = segmenter.plan_segments(speech, 60.0)
    _check(segs, 60.0)
    assert len(segs) < len(speech)


def test_plan_splits_long_region():
    segs = segmenter.plan_segments([(0.0, 40.0)], 40.0)
    assert len(segs) == 3
    _check(segs, 40.0)


def test_plan_drops_tiny_tail():
    # 14 s group, then a 1 s blip far away that cannot be merged without exceeding 15 s
    segs = segmenter.plan_segments([(0.0, 14.0), (30.0, 31.0)], 40.0)
    assert len(segs) == 1 and segs[0][1] <= 15.0


def test_plan_merges_short_middle_into_neighbour():
    segs = segmenter.plan_segments([(0.0, 10.0), (10.5, 11.5), (30.0, 40.0)], 45.0)
    _check(segs, 45.0)
    assert len(segs) == 2


def test_split_long_regions_cuts_at_quiet_point():
    sr = 16000
    y = np.random.default_rng(0).normal(0, 0.3, sr * 25).astype(np.float32)
    y[int(sr * 17.0): int(sr * 17.3)] = 0.0  # one quiet dip at 17 s
    parts = segmenter.split_long_regions([(0.0, 25.0)], y, sr, max_s=20.0)
    assert len(parts) == 2 and 16.9 <= parts[0][1] <= 17.4


def test_segment_file_with_fake_detect(tmp_path):
    sr = 16000
    src = tmp_path / "src.wav"
    sf.write(src, np.random.default_rng(1).normal(0, 0.1, sr * 30), sr)
    out = tmp_path / "segments"
    segs = segmenter.segment_file(src, out, detect=lambda a: [(0, 10), (11, 20), (21, 29)])
    assert [s["id"] for s in segs] == list(range(1, len(segs) + 1))
    for s in segs:
        info = sf.info(out / s["file"])
        assert info.samplerate == 16000
        assert abs(info.duration - s["duration"]) < 0.01
        assert 3.0 <= s["duration"] <= 15.0
    assert segs[0]["file"] == "0001.wav"


def test_segment_file_no_speech(tmp_path):
    src = tmp_path / "src.wav"
    sf.write(src, np.zeros(16000 * 5), 16000)
    try:
        segmenter.segment_file(src, tmp_path / "seg", detect=lambda a: [])
    except ValueError as e:
        assert "suara" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_plan_does_not_merge_across_long_pauses():
    segs = segmenter.plan_segments([(0.0, 4.0), (10.0, 14.0)], 20.0)
    assert len(segs) == 2 and segs[0][1] < 5.0 and segs[1][0] > 9.0


def test_plan_short_piece_after_long_pause_dropped_not_merged():
    segs = segmenter.plan_segments([(0.0, 2.0), (10.0, 13.0)], 20.0)
    assert all(e - s <= 4.0 for s, e in segs)
