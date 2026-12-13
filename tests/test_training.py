import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from balivoice import profiles, storage, training
from helpers import make_wav

FAKE = Path(__file__).with_name("fake_train.py")


def _segments(n, dur):
    return [{"id": i, "file": f"{i:04d}.wav", "start": 0.0, "end": dur, "duration": dur,
             "asr_text": "", "text": f"kalimat {i}", "use": True} for i in range(1, n + 1)]


@pytest.fixture
def prof(tmp_root, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "TRAIN_CMD", lambda cfg: [sys.executable, str(FAKE), "--config_path", str(cfg)])
    monkeypatch.setattr(training, "PRETRAINED", lambda: "/fake/VoxCPM2")
    monkeypatch.setattr(training, "HAS_GPU", lambda: True)
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.01")
    profiles.create_profile("Bli_Made", make_wav(tmp_path / "src.wav", 5), "")
    profiles.save_segments("Bli_Made", _segments(25, 9.0))
    yield "Bli_Made"
    if (act := training.active_run()):
        training.stop_run(*act)
        _wait(*act)


def _wait(profile, run, until=lambda i: i["status"] != "running", timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        info = training.run_info(profile, run)
        if until(info):
            return info
        time.sleep(0.05)
    raise AssertionError(f"timeout: {training.run_info(profile, run)}")


def test_manifest_rows_and_refusal(prof, tmp_path):
    segs = _segments(27, 9.0)
    segs[0]["use"] = False
    segs[1]["text"] = ""
    profiles.save_segments(prof, segs)
    n = training.build_manifest(prof, tmp_path / "m.jsonl")
    rows = [json.loads(l) for l in (tmp_path / "m.jsonl").read_text(encoding="utf-8").splitlines()]
    assert n == len(rows) == 25
    assert rows[0] == {"audio": str(profiles.segment_path(prof, segs[2])), "text": "kalimat 3", "duration": 9.0}
    assert Path(rows[0]["audio"]).is_absolute()

    profiles.save_segments(prof, _segments(10, 20.0))
    with pytest.raises(ValueError, match="20 segmen"):
        training.build_manifest(prof, tmp_path / "m.jsonl")
    profiles.save_segments(prof, _segments(25, 5.0))
    with pytest.raises(ValueError, match="3 menit"):
        training.build_manifest(prof, tmp_path / "m.jsonl")


def test_config_yaml_values(tmp_path):
    training.write_config(tmp_path / "c.yaml", pretrained_path="/p", manifest=tmp_path / "m.jsonl",
                          save_path=tmp_path / "run", num_iters=300, save_interval=50,
                          learning_rate=2e-4, r=16, alpha=16)
    c = yaml.safe_load((tmp_path / "c.yaml").read_text())
    assert c["pretrained_path"] == "/p" and c["train_manifest"] == str(tmp_path / "m.jsonl")
    assert c["save_path"] == str(tmp_path / "run")
    assert c["num_iters"] == c["max_steps"] == 300 and c["save_interval"] == 50
    assert c["learning_rate"] == 2e-4
    assert c["lora"] == {"enable_lm": True, "enable_dit": True, "enable_proj": False,
                         "r": 16, "alpha": 16, "dropout": 0.0}
    for k, v in {"batch_size": 2, "grad_accum_steps": 8, "warmup_steps": 50, "max_batch_tokens": 8192,
                 "num_workers": 2, "sample_rate": 16000, "out_sample_rate": 48000}.items():
        assert c[k] == v, k


def test_start_runs_to_finished_and_prunes(prof):
    run = training.start_run(prof, num_iters=40, save_interval=20)
    assert run == "run_001"
    info = _wait(prof, run)
    assert info["checkpoints"] == ["step_0000040", "step_0000020"]  # 39 hidden even before pruning
    info = _wait(prof, run, until=lambda i: i.get("exit_code") is not None)  # reaper done pruning
    assert info["status"] == "finished" and info["step"] == 40 and info["num_iters"] == 40
    assert info["last_loss"] == pytest.approx(1 / 40)
    assert info["checkpoints"] == ["step_0000040", "step_0000020"]
    assert training.checkpoints(prof) == ["run_001/step_0000040", "run_001/step_0000020"]
    d = training.run_dir(prof, run)
    assert (d / "step_0000040" / "optimizer.pth").exists()
    assert not (d / "step_0000020" / "optimizer.pth").exists()
    assert not (d / "step_0000020" / "scheduler.pth").exists()
    assert (d / "latest" / "optimizer.pth").exists()
    assert training.checkpoint_path(prof, "run_001/step_0000020") == d / "step_0000020"


def test_stop_then_resume(prof, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.02")
    run = training.start_run(prof, num_iters=300, save_interval=100)
    _wait(prof, run, until=lambda i: i["step"] >= 120)
    training.stop_run(prof, run)
    info = _wait(prof, run)
    assert info["status"] == "stopped"
    stopped_at = json.loads((training.run_dir(prof, run) / "latest" / "training_state.json").read_text())["step"]
    assert f"step_{stopped_at:07d}" in info["checkpoints"]
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.005")
    training.resume_run(prof, run)
    assert training.active_run() == (prof, run)
    assert _wait(prof, run)["status"] == "finished"
    with pytest.raises(ValueError, match="sudah selesai"):
        training.resume_run(prof, run)


def test_failed_process_status_and_tail(prof, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_FAIL", "1")
    run = training.start_run(prof, num_iters=40, save_interval=20)
    info = _wait(prof, run)
    assert info["status"] == "failed"
    assert any("CUDA out of memory" in line for line in info["log_tail"])


def test_dead_pid_reads_as_stopped(prof):
    run = training.start_run(prof, num_iters=40, save_interval=20)
    _wait(prof, run)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    meta = storage.read_json(training.run_dir(prof, run) / "run.json")
    storage.write_json(training.run_dir(prof, run) / "run.json", {**meta, "status": "running", "pid": dead.pid})
    # Colab restarted mid-run: training_state is behind num_iters
    (training.run_dir(prof, run) / "latest" / "training_state.json").write_text('{"step": 20}')
    import shutil
    shutil.rmtree(training.run_dir(prof, run) / "step_0000040")  # only the final save writes it
    assert training.run_info(prof, run)["status"] == "stopped"
    assert training.active_run() is None
    training.resume_run(prof, run)
    assert _wait(prof, run)["status"] == "finished"


def test_second_start_refused_while_running(prof, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.05")
    run = training.start_run(prof, num_iters=400, save_interval=100)
    profiles.create_profile("Ni_Luh", make_wav(tmp_path / "b.wav", 5), "")
    profiles.save_segments("Ni_Luh", _segments(25, 9.0))
    with pytest.raises(ValueError, match="sedang berjalan"):
        training.start_run("Ni_Luh")
    with pytest.raises(ValueError, match="sedang berjalan"):
        training.start_run(prof)
    training.stop_run(prof, run)
    assert _wait(prof, run)["status"] == "stopped"


def test_new_run_numbering(prof):
    assert training.list_runs(prof) == []
    first = training.start_run(prof, num_iters=10, save_interval=5)
    _wait(prof, first)
    second = training.start_run(prof, num_iters=10, save_interval=5)
    _wait(prof, second)
    assert training.list_runs(prof) == ["run_001", "run_002"]
    with pytest.raises(ValueError, match="run terakhir"):
        training.resume_run(prof, "run_001")


def test_manifest_is_snapshot_per_run(prof):
    first = training.start_run(prof, num_iters=10, save_interval=5)
    profiles.update_segment(prof, 1, text="teks dikoreksi")
    _wait(prof, first)
    old = (training.run_dir(prof, first) / "manifest.jsonl").read_text(encoding="utf-8")
    assert "teks dikoreksi" not in old and "kalimat 1" in old
    second = training.start_run(prof, num_iters=10, save_interval=5)
    _wait(prof, second)
    assert "teks dikoreksi" in (training.run_dir(prof, second) / "manifest.jsonl").read_text(encoding="utf-8")


def test_resume_refreshes_pretrained_path(prof, monkeypatch):
    # The HF cache path is local to the Colab VM; after a dead session the old path no longer exists.
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.03")
    monkeypatch.setattr(training, "PRETRAINED", lambda: "/old-vm/cache/VoxCPM2")
    run = training.start_run(prof, num_iters=300, save_interval=100)
    _wait(prof, run, until=lambda i: i["step"] >= 10)
    training.stop_run(prof, run)
    _wait(prof, run)
    monkeypatch.setattr(training, "PRETRAINED", lambda: "/new-vm/cache/VoxCPM2")
    training.resume_run(prof, run)
    cfg = yaml.safe_load((training.run_dir(prof, run) / "config.yaml").read_text())
    assert cfg["pretrained_path"] == "/new-vm/cache/VoxCPM2"
    training.stop_run(prof, run)
    _wait(prof, run)


def test_old_reaper_does_not_overwrite_resumed_run(prof, monkeypatch):
    real_prune = training._prune

    def slow_prune(d, n):
        time.sleep(1.0)  # Drive FUSE latency
        real_prune(d, n)

    monkeypatch.setattr(training, "_prune", slow_prune)
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.05")
    run = training.start_run(prof, num_iters=400, save_interval=100)
    _wait(prof, run, until=lambda i: i["step"] >= 20)
    training.stop_run(prof, run)
    while training.active_run():  # what h_train_stop waits for
        time.sleep(0.05)
    training.resume_run(prof, run)  # user clicks Lanjutkan right away
    time.sleep(1.5)
    assert training.active_run() == (prof, run)
    assert training.run_info(prof, run)["status"] == "running"


def test_checkpoints_exclude_untrained_step_zero(prof, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.05")
    run = training.start_run(prof, num_iters=400, save_interval=100)
    _wait(prof, run, until=lambda i: i["step"] >= 5)
    assert (training.run_dir(prof, run) / "step_0000000").is_dir()  # saved by the trainer, not pruned yet
    assert training.checkpoints(prof) == []
    assert "step_0000000" not in training.run_info(prof, run)["checkpoints"]


def _write_run(prof, run="run_001", num_iters=100, status="stopped"):
    d = training.run_dir(prof, run)
    d.mkdir(parents=True)
    storage.write_json(d / "run.json", {"run": run, "status": status, "pid": None, "num_iters": num_iters})
    return d


def test_eta_from_log_intervals(prof):
    d = _write_run(prof, num_iters=100, status="running")
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)", str(d / "config.yaml")])
    try:
        storage.write_json(d / "run.json", {**storage.read_json(d / "run.json"), "pid": sleeper.pid})
        (d / "train.log").write_text(
            "[train] step 30: loss/diff: 0.5, loss/stop: 0.01, lr: 0.0001, epoch: 1.0, grad_norm: 1.0, log interval: 20.00s\n"
            "[train] step 40: loss/diff: 0.4, loss/stop: 0.01, lr: 0.0001, epoch: 1.2, grad_norm: 1.0, log interval: 30.00s\n")
        info = training.run_info(prof, "run_001")
        assert info["status"] == "running" and info["step"] == 41
        assert info["eta_s"] == pytest.approx((100 - 41) * 3.0)
    finally:
        sleeper.kill()
        sleeper.wait()
    assert training.run_info(prof, "run_001")["eta_s"] is None  # not running


def test_stop_before_handler_reads_stopped(prof, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_STARTUP", "3")
    run = training.start_run(prof, num_iters=40, save_interval=20)
    time.sleep(0.5)
    training.stop_run(prof, run)
    info = _wait(prof, run)
    assert info["status"] == "stopped"


def test_saved_step_tolerates_partial_json(prof):
    d = _write_run(prof)
    (d / "latest").mkdir()
    (d / "latest" / "training_state.json").write_text('{"st')
    assert training.run_info(prof, "run_001")["step"] == 0


def test_finished_from_step_folder_when_latest_missing(prof):
    d = _write_run(prof, num_iters=100, status="running")
    (d / "step_0000100").mkdir()
    (d / "step_0000100" / "training_state.json").write_text('{"step": 100}')
    storage.write_json(d / "run.json", {**storage.read_json(d / "run.json"), "pid": 999999999})
    assert training.run_info(prof, "run_001")["status"] == "finished"


def test_delete_run_refused_while_running_then_ok(prof, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.05")
    run = training.start_run(prof, num_iters=400, save_interval=100)
    with pytest.raises(ValueError, match="sedang berjalan"):
        training.delete_run(prof, run)
    training.stop_run(prof, run)
    _wait(prof, run)
    training.delete_run(prof, run)
    assert training.list_runs(prof) == [] and not training.run_dir(prof, run).exists()


def test_partial_final_checkpoint_is_not_finished(prof):
    # the trainer mkdirs step_{num_iters} before writing; a VM death mid-save leaves it incomplete
    d = _write_run(prof, num_iters=100, status="running")
    for step in (50, 99):
        (d / f"step_{step:07d}").mkdir()
        (d / f"step_{step:07d}" / "training_state.json").write_text(json.dumps({"step": step}))
    (d / "step_0000100").mkdir()
    (d / "step_0000100" / "lora_weights.safetensors").write_bytes(b"half")
    storage.write_json(d / "run.json", {**storage.read_json(d / "run.json"), "pid": 999999999})
    info = training.run_info(prof, "run_001")
    assert info["status"] == "stopped"
    assert training.checkpoints(prof) == ["run_001/step_0000099", "run_001/step_0000050"]
    training._prune(d, 100)
    assert (d / "step_0000099").is_dir()  # the last complete checkpoint survives


def test_crash_while_stopping_reads_failed(prof, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0.05")
    monkeypatch.setenv("FAKE_TRAIN_SAVE_CRASH", "1")
    run = training.start_run(prof, num_iters=400, save_interval=100)
    time.sleep(1.0)
    training.stop_run(prof, run)
    assert _wait(prof, run, until=lambda i: i.get("exit_code") is not None)["status"] == "failed"


def test_run_numbers_never_reused_after_delete(prof, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0")
    first = training.start_run(prof, num_iters=4, save_interval=2)
    _wait(prof, first)
    second = training.start_run(prof, num_iters=4, save_interval=2)
    _wait(prof, second)
    training.delete_run(prof, second)
    third = training.start_run(prof, num_iters=4, save_interval=2)
    _wait(prof, third)
    assert (first, second, third) == ("run_001", "run_002", "run_003")


def test_eta_ignores_log_lines_from_before_resume(prof):
    d = _write_run(prof, num_iters=100, status="running")
    old = ("[train] step 30: loss/diff: 0.5, loss/stop: 0.01, lr: 0.0001, epoch: 1.0, grad_norm: 1.0, log interval: 20.00s\n"
           "[train] step 40: loss/diff: 0.4, loss/stop: 0.01, lr: 0.0001, epoch: 1.2, grad_norm: 1.0, log interval: 30.00s\n")
    (d / "train.log").write_text(old)
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)", str(d / "config.yaml")])
    try:
        storage.write_json(d / "run.json", {**storage.read_json(d / "run.json"), "pid": sleeper.pid,
                                            "log_offset": len(old.encode())})
        with open(d / "train.log", "a") as f:  # first interval after resume includes model loading
            f.write("[train] step 50: loss/diff: 0.3, loss/stop: 0.01, lr: 0.0001, epoch: 1.4, grad_norm: 1.0, log interval: 300.00s\n")
        assert training.run_info(prof, "run_001")["eta_s"] is None
        with open(d / "train.log", "a") as f:
            f.write("[train] step 60: loss/diff: 0.3, loss/stop: 0.01, lr: 0.0001, epoch: 1.6, grad_norm: 1.0, log interval: 30.00s\n")
        assert training.run_info(prof, "run_001")["eta_s"] == pytest.approx((100 - 61) * 3.0)
    finally:
        sleeper.kill()
        sleeper.wait()


def test_launch_records_log_offset(prof, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_DELAY", "0")
    run = training.start_run(prof, num_iters=4, save_interval=2)
    _wait(prof, run)
    size = (training.run_dir(prof, run) / "train.log").stat().st_size
    meta = storage.read_json(training.run_dir(prof, run) / "run.json")
    assert meta["log_offset"] == 0 and size > 0


def test_reused_pid_of_another_process_is_not_running(prof):
    # a new Colab VM can hand the old run's pid to an unrelated process
    d = _write_run(prof, num_iters=100, status="running")
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        storage.write_json(d / "run.json", {**storage.read_json(d / "run.json"), "pid": other.pid})
        assert training.run_info(prof, "run_001")["status"] == "stopped"
        assert training.active_run() is None
    finally:
        other.kill()
        other.wait()


def test_training_refused_without_gpu(prof, monkeypatch):
    # VoxCPM's trainer autocasts with CUDA only; on CPU it crashes on a bf16/float mismatch
    monkeypatch.setattr(training, "HAS_GPU", lambda: False)
    with pytest.raises(ValueError, match="GPU"):
        training.start_run(prof, num_iters=4, save_interval=2)
    assert training.list_runs(prof) == []
