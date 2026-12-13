"""setup_colab.sh must repair a half-installed ASR env on re-run (stubbed commands, no network)."""
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup_colab.sh"


def _stub(bin_dir: Path, name: str, body: str) -> None:
    p = bin_dir / name
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(0o755)


def test_rerun_repairs_broken_asr_env(tmp_path):
    bin_dir, env = tmp_path / "bin", tmp_path / "asr-env"
    bin_dir.mkdir()
    log = tmp_path / "log"
    for cmd in ("pip", "apt-get", "ffmpeg"):
        _stub(bin_dir, cmd, f'echo "{cmd} $*" >> {log}\n')
    _stub(bin_dir, "ldconfig", "echo libsndfile.so.1\n")
    # `uv venv` creates a python that cannot import omnilingual_asr until `uv pip install` ran.
    _stub(bin_dir, "uv", f'''echo "uv $*" >> {log}
if [ "$1" = venv ]; then mkdir -p "$2/bin"; printf '#!/usr/bin/env bash\\n[ -f {env}/ok ]\\n' > "$2/bin/python"; chmod +x "$2/bin/python"; fi
if [ "$1" = pip ] && [ -n "${{FAIL_INSTALL:-}}" ]; then exit 1; fi
if [ "$1" = pip ]; then touch {env}/ok; fi
''')
    base = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "ASR_ENV": str(env)}
    first = subprocess.run(["bash", str(SCRIPT)], env={**base, "FAIL_INSTALL": "1"}, capture_output=True, text=True)
    assert first.returncode != 0 and (env / "bin" / "python").exists()
    second = subprocess.run(["bash", str(SCRIPT)], env=base, capture_output=True, text=True)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "Lingkungan ASR siap" in second.stdout


def _env(tmp_path, uv_body):
    bin_dir, env = tmp_path / "bin", tmp_path / "asr-env"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "log"
    for cmd in ("pip", "apt-get", "ffmpeg"):
        _stub(bin_dir, cmd, f'echo "{cmd} $*" >> {log}\n')
    _stub(bin_dir, "ldconfig", "echo libsndfile.so.1\n")
    _stub(bin_dir, "uv", f'echo "uv $*" >> {log}\n' + uv_body.format(env=env))
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "ASR_ENV": str(env)}, log


def test_torchaudio_pinned_to_fairseq2_torch(tmp_path):
    # fairseq2n 0.6 pins torch==2.8.0; torchaudio>=2.9 declares no torch pin and breaks with
    # "undefined symbol: torch_library_impl" (seen on Colab), so torchaudio must be pinned too.
    env, log = _env(tmp_path, '''if [ "$1" = venv ]; then mkdir -p "$2/bin"; printf '#!/usr/bin/env bash\\nexit 0\\n' > "$2/bin/python"; chmod +x "$2/bin/python"; fi\n''')
    subprocess.run(["bash", str(SCRIPT)], env={**env, "ASR_ENV": str(tmp_path / "fresh")}, capture_output=True, text=True)
    lines = [l for l in log.read_text().splitlines() if l.startswith("uv pip install")]
    assert lines and "torch==2.8.0" in lines[0] and "torchaudio==2.8.0" in lines[0]
    # fairseq2 0.6 pins numpy~=1.23, but pyarrow 26 needs NumPy>=2 at import (seen on Colab).
    assert "pyarrow==25.0.0" in lines[0]


def test_broken_asr_env_fails_loudly(tmp_path):
    # install "succeeds" but the import still fails -> the script must exit non-zero
    env, _ = _env(tmp_path, '''if [ "$1" = venv ]; then mkdir -p "$2/bin"; printf '#!/usr/bin/env bash\\nexit 1\\n' > "$2/bin/python"; chmod +x "$2/bin/python"; fi\n''')
    r = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "Instalasi selesai" not in r.stdout
    assert "GAGAL" in r.stdout + r.stderr
