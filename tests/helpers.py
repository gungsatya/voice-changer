import numpy as np
import soundfile as sf


def make_wav(path, seconds=30.0, sr=16000):
    sf.write(path, np.random.default_rng(0).normal(0, 0.1, int(sr * seconds)), sr)
    return path


FAKE_REGIONS = [(0.0, 4.5), (5.0, 9.5), (10.0, 19.8), (20.5, 29.5)]


def fake_detect(_audio):
    return FAKE_REGIONS
