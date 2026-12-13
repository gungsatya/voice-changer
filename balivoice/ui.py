"""BaliVoice Gradio UI (Bahasa Indonesia). Handlers are module-level so tests can call them."""

import errno
import time
from functools import wraps

import gradio as gr

from . import asr, profiles, projects, storage, training, tts

PAGE = 10
# All GPU/CPU-heavy jobs share one queue so ASR, VAD and TTS never run at the same time.
# (default_concurrency_limit applies per listener, not globally.)
GPU = {"concurrency_id": "gpu", "concurrency_limit": 1}
MIN_TRAIN_S = 5 * 60
STOP_WAIT_S = 30

# Swappable in tests.
ENGINE = tts.engine
DETECT = None  # None -> Silero VAD
TRANSCRIBE = asr.transcribe

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_md,
)
CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto !important; }
#bv-header h1 { margin-bottom: 0; letter-spacing: -0.02em; }
#bv-header p { color: var(--body-text-color-subdued); margin-top: 4px; }
.bv-row { border-bottom: 1px solid var(--border-color-primary); padding: 6px 0; }
.bv-idx { font-variant-numeric: tabular-nums; color: var(--body-text-color-subdued); }
.bv-hint { color: var(--body-text-color-subdued); font-size: 0.92em; }
"""

CONSENT = (
    "Gunakan hanya rekaman orang yang sudah **memberi izin** suaranya dikloning. "
    "Lisensi VoxCPM melarang peniruan identitas, penipuan, dan disinformasi."
)


DRIVE_ERRNOS = {errno.ENOTCONN, errno.EIO, errno.ESTALE}


def _is_drive_error(e: OSError) -> bool:
    """Drive FUSE disconnects surface as ENOTCONN/EIO/ESTALE, or as any OSError on a path under the data root.
    Other OSErrors (huggingface_hub HTTP errors, ConnectionResetError, missing ffmpeg) are not Drive's."""
    if e.errno in DRIVE_ERRNOS:
        return True
    root = str(storage.root())
    return any(isinstance(f, str) and f.startswith(root) for f in (e.filename, getattr(e, "filename2", None)))


def _friendly(fn):
    """Turn ValueError/RuntimeError into a visible gr.Error with the Indonesian message."""

    @wraps(fn)
    def inner(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except gr.Error:
            raise
        except (ValueError, RuntimeError) as e:
            raise gr.Error(str(e)) from e
        except OSError as e:
            if _is_drive_error(e):
                raise gr.Error("Google Drive tidak bisa dibaca/ditulis — koneksi Drive di Colab mungkin putus. "
                               "Pilih Runtime → Restart session, lalu jalankan ulang semua sel. "
                               f"({e.strerror or e})") from e
            # network/Hugging Face download errors, a missing tool, …: say what happened, don't blame Drive
            raise gr.Error(f"Gagal: {e}") from e

    return inner


def _need(value, what: str):
    if not value:
        raise ValueError(f"Pilih {what} terlebih dahulu.")
    return value


def _guard_training():
    if training.active_run():
        raise ValueError(training.BUSY)


def _fmt_dur(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m} mnt {s:02d} dtk"


# ---------- summaries ----------
def profile_summary(name) -> str:
    if not name:
        return "Pilih profil di atas, atau buat profil baru."
    info = profiles.get_info(name)
    segs = profiles.load_segments(name)
    if not segs:
        return f"**{name}** · rekaman {_fmt_dur(info.get('source_duration', 0))}. Langkah berikutnya: **Potong otomatis**."
    used = profiles.used_duration(name)
    with_text = sum(1 for s in segs if s["text"])
    parts = [
        f"**{name}** · {len(segs)} segmen · {with_text} bertranskrip · dipakai **{_fmt_dur(used)}**",
    ]
    if info["stage"] == "segmented":
        parts.append("Langkah berikutnya: **Buat draf transkrip**, lalu koreksi teksnya di bawah.")
    elif used < MIN_TRAIN_S:
        parts.append("⚠️ Data yang dipakai kurang dari 5 menit — hasil pelatihan nanti bisa kurang baik.")
    return "  \n".join(parts)


def reference_view(name):
    if not name:
        return "", None
    try:
        path, text = profiles.get_reference(name)
    except ValueError as e:
        return f"<span class='bv-hint'>{e}</span>", None
    return f"**Klip referensi** · {text}", str(path)


def project_summary(name) -> str:
    if not name:
        return "Pilih proyek, atau buat proyek baru dari teks pidato."
    p = projects.load_project(name)
    st = [s["status"] for s in p["sentences"]]
    lines = [f"**{name}** · profil {p['profile']} · {len(st)} kalimat · "
             f"{st.count('pending')} belum · {st.count('generated')} sudah · {st.count('ok')} OK"]
    if not training.checkpoints(p["profile"]):
        lines.append("Belum ada checkpoint — latih dulu di langkah 2, atau generate tanpa LoRA.")
    if "pending" in st:
        lines.append("Langkah berikutnya: **Generate semua kalimat**.")
    elif "generated" in st:
        lines.append("Dengarkan tiap kalimat, **Ulang** yang kurang pas, centang **OK**, lalu **Gabungkan**.")
    else:
        lines.append("Semua kalimat OK — tekan **Gabungkan → WAV**.")
    return "  \n".join(lines)


def refresh_profile_panels(name):
    """Profile summary + reference panel, re-read from Drive after any segment edit."""
    return profile_summary(name), *reference_view(name)


# ---------- profile handlers ----------
@_friendly
def h_create_profile(name, notes, upload):
    meta = profiles.create_profile(name, upload, notes)
    gr.Info(f"Profil '{meta['name']}' dibuat.")
    return gr.update(choices=profiles.list_profiles(), value=meta["name"]), profile_summary(meta["name"])


@_friendly
def h_segment(name, tick, force, progress=gr.Progress()):
    _need(name, "profil")
    _guard_training()
    progress(0.1, desc="Mendeteksi suara dan memotong rekaman…")
    segs = profiles.run_segmentation(name, detect=DETECT, force=bool(force))
    gr.Info(f"{len(segs)} segmen dibuat.")
    return tick + 1, 0


@_friendly
def h_transcribe(name, tick, progress=gr.Progress()):
    _need(name, "profil")
    _guard_training()
    segs = profiles.load_segments(name)
    if not segs:
        raise ValueError("Potong rekaman terlebih dahulu.")
    progress(0, desc="Memuat model ASR (unduhan pertama bisa beberapa menit)…")
    texts = TRANSCRIBE(
        [profiles.segment_path(name, s) for s in segs],
        on_progress=lambda d, t: progress(d / max(t, 1), desc=f"Transkripsi {d}/{t}"),
    )
    profiles.apply_asr(name, {s["id"]: t for s, t in zip(segs, texts)})
    if profiles.get_info(name).get("reference_id") is None and (ref := profiles.suggest_reference(name)):
        profiles.set_reference(name, ref)
    gr.Info("Draf transkrip selesai. Koreksi teksnya sebelum dipakai.")
    return tick + 1


@_friendly
def h_save_text(name, seg_id, text):
    profiles.update_segment(name, seg_id, text=text)
    return refresh_profile_panels(name)


@_friendly
def h_set_use(name, seg_id, use):
    profiles.update_segment(name, seg_id, use=use)
    return refresh_profile_panels(name)


@_friendly
def h_set_ref(name, seg_id, tick):
    profiles.set_reference(name, seg_id)
    return tick + 1


# ---------- project handlers ----------
@_friendly
def h_create_project(name, profile, text):
    _need(profile, "profil suara")
    p = projects.create_project(name, profile, text)
    gr.Info(f"Proyek '{p['name']}' dibuat dengan {len(p['sentences'])} kalimat.")
    return gr.update(choices=projects.list_projects(), value=p["name"]), project_summary(p["name"])


@_friendly
def h_generate_all(name, tick, progress=gr.Progress()):
    _need(name, "proyek")
    progress(0, desc="Memuat VoxCPM2 (unduhan pertama bisa beberapa menit)…")
    n = projects.generate_missing(
        name, ENGINE, on_progress=lambda d, t: progress(d / max(t, 1), desc=f"Kalimat {d}/{t}")
    )
    gr.Info(f"{n} kalimat di-generate." if n else "Semua kalimat sudah punya audio.")
    return tick + 1


@_friendly
def h_regenerate(name, idx, tick):
    projects.generate_sentence(name, idx, ENGINE, new_seed=True)
    return tick + 1


@_friendly
def h_save_sentence(name, idx, text, tick):
    before = next(s for s in projects.load_project(name)["sentences"] if s["idx"] == idx)["text"]
    after = projects.update_sentence(name, idx, text=text)["text"]
    return tick + 1 if after != before else tick


@_friendly
def h_set_ok(name, idx, ok):
    projects.update_sentence(name, idx, ok=ok)


@_friendly
def h_settings(name, cfg, steps):
    if name:
        projects.update_settings(name, cfg=cfg, steps=steps)


@_friendly
def h_merge(name, pause_s):
    _need(name, "proyek")
    path, not_ok = projects.merge(name, pause_s)
    msg = f"Tersimpan di Drive: `{path}`"
    if not_ok:
        msg += f"  \n⚠️ {not_ok} kalimat belum ditandai OK."
    return str(path), msg


def h_project_settings(name):
    if not name:
        return 0.4, 2.0, 10
    p = projects.load_project(name)
    return p["pause_s"], p["cfg"], p["steps"]


def _pager(page, total):
    pages = max(1, -(-total // PAGE))
    page = min(max(0, page), pages - 1)
    return page, pages


# ---------- training (tab 2) ----------
STATUS_ID = {"running": "berjalan", "stopped": "dihentikan", "finished": "selesai", "failed": "gagal"}


def train_data_summary(name) -> str:
    if not name:
        return "Pilih profil di atas."
    segs = [s for s in profiles.load_segments(name) if s["use"] and s["text"].strip()]
    secs = sum(s["duration"] for s in segs)
    line = f"**{name}** · data latih: {len(segs)} segmen · {_fmt_dur(secs)}"
    if len(segs) < training.MIN_SEGMENTS or secs < training.MIN_SECONDS:
        line += (f"  \n⚠️ Belum cukup untuk dilatih — minimal {training.MIN_SEGMENTS} segmen dan 3 menit "
                 "yang dipakai dan bertranskrip (langkah 1).")
    else:
        if secs < MIN_TRAIN_S:
            line += "  \nBisa dilatih, tetapi data di bawah 5 menit — hasilnya bisa kurang baik."
        if not training.list_runs(name):
            line += "  \nLangkah berikutnya: atur iterasi lalu tekan **Latih (run baru)**."
    return line


def _run_line(info: dict) -> str:
    label = STATUS_ID.get(info["status"], info["status"])
    line = f"**{info['run']}** · {label} · langkah {info['step']} / {info['num_iters']}"
    if info["last_loss"] is not None:
        line += f" · loss {info['last_loss']:.4f}"
    if info.get("eta_s") is not None:
        line += f" · sisa ± {max(1, round(info['eta_s'] / 60))} mnt"
    if info["status"] == "running" and info["step"] == 0:
        line += "  \nMenyiapkan model dan data — pemuatan pertama bisa beberapa menit."
    elif info["status"] == "failed":
        line += "  \n⚠️ Pelatihan gagal — lihat log di bawah. Kehabisan memori GPU? Pakai A100 atau kecilkan rank."
    elif info["status"] == "stopped" and info.get("can_resume"):
        line += "  \nTekan **Lanjutkan run terakhir** untuk melanjutkan dari checkpoint terakhir."
    elif info["status"] == "stopped":
        line += "  \nDihentikan sebelum checkpoint pertama — mulai run baru."
    elif info["status"] == "finished":
        line += f"  \n{len(info['checkpoints'])} checkpoint siap dipakai di langkah 3."
    return line


def train_view(name):
    """(status md, log text, runs table, timer update, stop button update, resume button update)."""
    off = gr.update(interactive=False)
    if not name:
        return "", "", [], gr.update(active=False), off, off
    runs = training.list_runs(name)
    if not runs:
        return ("Belum ada run.", "", [],
                gr.update(active=False), off, off)
    infos = [training.run_info(name, r) for r in runs]
    last = infos[-1]
    running = last["status"] == "running"
    table = [[i["run"], STATUS_ID.get(i["status"], i["status"]), f"{i['step']} / {i['num_iters']}",
              len(i["checkpoints"]), i.get("created_at", "")] for i in reversed(infos)]
    act = training.active_run()
    can_resume = last["status"] in ("stopped", "failed") and act is None and last["can_resume"]
    return (_run_line(last), "\n".join(last["log_tail"]), table, gr.update(active=running),
            gr.update(interactive=running), gr.update(interactive=can_resume))


@_friendly
def h_train_start(name, iters, every, lr, rank, progress=gr.Progress()):
    _need(name, "profil")
    progress(0, desc="Menyiapkan data dan model dasar (unduhan pertama bisa beberapa menit)…")
    if hasattr(ENGINE, "unload"):
        ENGINE.unload()  # free the GPU for training
    run = training.start_run(name, num_iters=int(iters), save_interval=int(every), learning_rate=float(lr),
                             r=int(rank), alpha=int(rank))
    gr.Info(f"{run} dimulai. Status diperbarui otomatis setiap 5 detik.")
    return train_view(name)


@_friendly
def h_train_stop(name):
    _need(name, "profil")
    act = training.active_run()
    if not act or act[0] != name:
        raise ValueError("Tidak ada pelatihan yang berjalan untuk profil ini.")
    training.stop_run(*act)
    end = time.time() + STOP_WAIT_S  # the trainer saves the current step before it exits
    while time.time() < end and training.active_run() == act:
        time.sleep(0.2)
    gr.Info("Pelatihan dihentikan; checkpoint langkah terakhir tersimpan di Drive.")
    return train_view(name)


@_friendly
def h_train_resume(name, progress=gr.Progress()):
    _need(name, "profil")
    runs = training.list_runs(name)
    if not runs:
        raise ValueError("Belum ada run untuk dilanjutkan.")
    progress(0, desc="Melanjutkan dari checkpoint terakhir…")
    if hasattr(ENGINE, "unload"):
        ENGINE.unload()
    training.resume_run(name, runs[-1])
    gr.Info(f"{runs[-1]} dilanjutkan.")
    return train_view(name)


@_friendly
def h_delete_run(name, run, confirm):
    _need(name, "profil")
    _need(run, "run")
    if not confirm:
        raise ValueError("Centang konfirmasi dulu — run dan semua checkpoint-nya akan dihapus permanen dari Drive.")
    training.delete_run(name, run)
    gr.Info(f"{run} dihapus dari Drive.")
    return train_view(name)


def run_choices(name):
    return gr.update(choices=training.list_runs(name)[::-1] if name else [], value=None)


def lora_view(project):
    """(Pakai LoRA checkbox update, checkpoint dropdown update) for the project's own profile."""
    if not project:
        return (gr.update(value=False, interactive=False, info="Pilih proyek dulu."),
                gr.update(choices=[], value=None, interactive=False))
    p = projects.load_project(project)
    ckpts = training.checkpoints(p["profile"])
    if not ckpts:
        if p["lora"]:
            projects.update_settings(project, lora=False)
        return (gr.update(value=False, interactive=False, info="Belum ada checkpoint — latih di langkah 2."),
                gr.update(choices=[], value=None, interactive=False))
    ckpt = p["checkpoint"] if p["checkpoint"] in ckpts else ckpts[0]
    if ckpt != p["checkpoint"]:
        projects.update_settings(project, checkpoint=ckpt)
    return (gr.update(value=p["lora"], interactive=True,
                      info=f"Profil {p['profile']} · {len(ckpts)} checkpoint. Kalimat lama tidak berubah — Ulang yang perlu."),
            gr.update(choices=ckpts, value=ckpt, interactive=True))


def project_profile_view(project):
    """'Profil suara proyek' dropdown: the voice an existing project is generated with."""
    if not project:
        return gr.update(choices=profiles.list_profiles(), value=None, interactive=False)
    return gr.update(choices=profiles.list_profiles(), value=projects.load_project(project)["profile"],
                     interactive=True)


def new_project_profile_view(active, current):
    """'Profil suara' for a new project: keep the user's pick, else follow the active profile."""
    names = profiles.list_profiles()
    return gr.update(choices=names, value=current if current in names else (active if active in names else None))


@_friendly
def h_set_project_profile(project, profile, tick):
    _need(project, "proyek")
    _need(profile, "profil suara")
    old = projects.load_project(project)["profile"]
    projects.set_profile(project, profile)
    if profile != old:
        gr.Info(f"Proyek '{project}' sekarang memakai profil {profile}. "
                "Semua kalimat kembali ke 'belum' — generate ulang dengan suara ini.")
    return project_summary(project), *lora_view(project), tick + 1


@_friendly
def h_lora_settings(project, lora, ckpt):
    if project:
        projects.update_settings(project, lora=bool(lora), checkpoint=ckpt or "")


def _busy_chain(btn, label, busy_label, fn, inputs, outputs, progress_on, after=None):
    """Long GPU job behind a button: the button turns into a disabled "busy" label at once, the
    progress bar is drawn on a visible component (the job itself only outputs hidden State), and
    the button is restored afterwards.

    Gradio 6.33's frontend does not run `.then` listeners after an error, only `.failure` ones
    (despite the docs), so the restore is attached to the failure path of every step too."""
    def restore():
        return gr.update(value=label, interactive=True)

    ev = btn.click(lambda: gr.update(value=busy_label, interactive=False), None, btn, queue=False)
    ev = ev.then(fn, inputs, outputs, show_progress="full", show_progress_on=progress_on, **GPU)
    ev.failure(restore, None, btn, queue=False)
    if after:
        ev = ev.success(*after)
        ev.failure(restore, None, btn, queue=False)
    return ev.then(restore, None, btn, queue=False)


# ---------- layout ----------
def build_app() -> gr.Blocks:
    with gr.Blocks(title="BaliVoice") as demo:
        seg_tick = gr.State(0)
        seg_page = gr.State(0)
        sen_tick = gr.State(0)
        sen_page = gr.State(0)

        with gr.Column(elem_id="bv-header"):
            gr.Markdown("# BaliVoice\nKloning suara dan logat bahasa Bali dari rekaman pidato, lalu buat pidato baru dari teks.")
        with gr.Row(equal_height=True):
            profile_dd = gr.Dropdown(profiles.list_profiles(), value=None, label="Profil suara aktif", scale=3)
            refresh_btn = gr.Button("Muat ulang", size="sm", scale=0, min_width=110)
        with gr.Accordion("Profil baru", open=False):
            with gr.Row():
                new_name = gr.Textbox(label="Nama profil", placeholder="Bli_Made_Buleleng")
                new_notes = gr.Textbox(label="Catatan logat/daerah (opsional)", placeholder="Logat Buleleng, pidato adat")
            new_file = gr.File(label="Rekaman pidato (WAV/MP3/M4A)", file_types=["audio"], type="filepath")
            new_btn = gr.Button("Buat profil", variant="primary")

        with gr.Tabs():
            # ---------------- 1 · Siapkan Data ----------------
            with gr.Tab("1 · Siapkan Data"):
                gr.Markdown(CONSENT, elem_classes="bv-hint")
                prof_md = gr.Markdown(profile_summary(None))
                with gr.Row(equal_height=True):
                    seg_btn = gr.Button("Potong otomatis")
                    asr_btn = gr.Button("Buat draf transkrip")
                reseg = gr.Checkbox(False, label="Potong ulang — hapus semua transkrip yang sudah dikoreksi "
                                    "(cadangan disimpan di Drive)")
                with gr.Row(equal_height=True):
                    ref_md = gr.Markdown()
                    ref_audio = gr.Audio(label="Klip referensi", type="filepath", interactive=False)
                gr.Markdown(
                    "Koreksi teks setiap segmen persis seperti yang diucapkan. Perubahan tersimpan otomatis "
                    "ke Drive saat kotak teks ditinggalkan. Hilangkan centang **Pakai** untuk segmen yang "
                    "berisi tepuk tangan, musik, atau suara orang lain.",
                    elem_classes="bv-hint",
                )

                @gr.render(inputs=[profile_dd, seg_page, seg_tick])
                def segment_editor(name, page, _tick):
                    if not name:
                        return
                    segs = profiles.load_segments(name)
                    if not segs:
                        gr.Markdown("Belum ada segmen.", elem_classes="bv-hint")
                        return
                    page, pages = _pager(page, len(segs))
                    ref_id = profiles.get_info(name).get("reference_id")
                    # No `key=` on purpose: keyed components keep their old browser value on re-render,
                    # but the truth lives on Drive and must win after every re-render.
                    for s in segs[page * PAGE:(page + 1) * PAGE]:
                        sid = s["id"]
                        with gr.Row(equal_height=True, elem_classes="bv-row"):
                            star = " · referensi" if sid == ref_id else ""
                            gr.Markdown(f"**{sid:03d}**  \n{s['duration']:.1f} dtk{star}", elem_classes="bv-idx", min_height=0)
                            gr.Audio(str(profiles.segment_path(name, s)), type="filepath", interactive=False,
                                     show_label=False, scale=3)
                            txt = gr.Textbox(s["text"], show_label=False, lines=2, scale=5,
                                             placeholder="(teks kosong — segmen tidak dipakai)", interactive=True)
                            with gr.Column(scale=1, min_width=120):
                                use = gr.Checkbox(s["use"], label="Pakai", interactive=True)
                                ref = gr.Button("Jadikan referensi", size="sm")
                        panels = [prof_md, ref_md, ref_audio]  # handlers save, then return the fresh panels
                        txt.blur(lambda t, sid=sid: h_save_text(name, sid, t), txt, panels, show_progress="hidden")
                        use.input(lambda u, sid=sid: h_set_use(name, sid, u), use, panels, show_progress="hidden")
                        ref.click(lambda tk, sid=sid: h_set_ref(name, sid, tk), seg_tick, seg_tick)
                    with gr.Row():
                        prev_b = gr.Button("← Sebelumnya", size="sm", interactive=page > 0)
                        gr.Markdown(f"Halaman {page + 1} dari {pages}", elem_classes="bv-hint")
                        next_b = gr.Button("Berikutnya →", size="sm", interactive=page < pages - 1)
                    prev_b.click(lambda: page - 1, None, seg_page)
                    next_b.click(lambda: page + 1, None, seg_page)

            # ---------------- 2 · Latih ----------------
            with gr.Tab("2 · Latih") as train_tab:
                gr.Markdown("Latih **LoRA** VoxCPM2 dari segmen yang dipakai di langkah 1, agar pelafalan dan "
                            "logat bahasa Bali melekat. Setiap **Latih** membuat run baru di Drive; run lama "
                            "tidak ditimpa.", elem_classes="bv-hint")
                train_data_md = gr.Markdown()
                with gr.Row():
                    iters = gr.Slider(100, 2000, value=500, step=100, label="Jumlah iterasi")
                    every = gr.Slider(50, 500, value=100, step=50, label="Simpan checkpoint setiap")
                with gr.Accordion("Lanjutan", open=False):
                    with gr.Row():
                        lr = gr.Number(1e-4, label="Learning rate", minimum=1e-6, maximum=1e-3, step=1e-5)
                        rank = gr.Dropdown([8, 16, 32, 64], value=32, label="LoRA rank",
                                           info="Lebih kecil = lebih hemat memori GPU.")
                with gr.Row(equal_height=True):
                    train_btn = gr.Button("Latih (run baru)", variant="primary", scale=2)
                    stop_btn = gr.Button("Hentikan", interactive=False, scale=1)
                    resume_btn = gr.Button("Lanjutkan run terakhir", interactive=False, scale=1)
                train_md = gr.Markdown()
                train_log = gr.Code(label="Log terakhir", language=None, lines=8, interactive=False)
                runs_table = gr.Dataframe(headers=["Run", "Status", "Langkah", "Checkpoint", "Dibuat"],
                                          datatype=["str", "str", "str", "number", "str"],
                                          interactive=False, label="Semua run")
                gr.Markdown("Dengarkan hasil tiap checkpoint di langkah 3 — checkpoint terakhir belum tentu "
                            "yang terbaik.", elem_classes="bv-hint")
                with gr.Accordion("Kelola run", open=False):
                    with gr.Row(equal_height=True):
                        del_run = gr.Dropdown([], value=None, label="Run", scale=2)
                        del_ok = gr.Checkbox(False, label="Ya, hapus permanen dari Drive", scale=2)
                        del_btn = gr.Button("Hapus run", variant="stop", scale=1)
                train_timer = gr.Timer(5, active=False)

            # ---------------- 3 · Buat Pidato ----------------
            with gr.Tab("3 · Buat Pidato") as speech_tab:
                with gr.Row(equal_height=True):
                    project_dd = gr.Dropdown(projects.list_projects(), value=None, label="Proyek pidato", scale=3)
                    proj_prof_dd = gr.Dropdown(profiles.list_profiles(), value=None, label="Profil suara proyek",
                                               interactive=False, scale=2,
                                               info="Ganti untuk memakai suara lain; kalimat perlu di-generate ulang.")
                with gr.Accordion("Proyek baru", open=False):
                    proj_name = gr.Textbox(label="Nama proyek", placeholder="Pidato_Odalan")
                    proj_profile = gr.Dropdown(profiles.list_profiles(), value=None, label="Profil suara",
                                               info="Suara yang dipakai proyek ini (bisa diganti nanti).")
                    proj_text = gr.Textbox(label="Teks pidato bahasa Bali", lines=10,
                                           placeholder="Om Swastyastu. Ida dane sareng sami sane wangiang titiang…")
                    gr.Markdown("Teks dipecah otomatis per kalimat.", elem_classes="bv-hint")
                    proj_btn = gr.Button("Buat proyek", variant="primary")
                proj_md = gr.Markdown(project_summary(None))
                with gr.Row(equal_height=True):
                    lora_cb = gr.Checkbox(False, label="Pakai LoRA", interactive=False, scale=1)
                    ckpt_dd = gr.Dropdown([], value=None, label="Checkpoint", interactive=False, scale=2)
                gen_btn = gr.Button("Generate semua kalimat", variant="primary")

                @gr.render(inputs=[project_dd, sen_page, sen_tick])
                def sentence_list(name, page, _tick):
                    if not name:
                        return
                    sents = projects.load_project(name)["sentences"]
                    page, pages = _pager(page, len(sents))
                    for s in sents[page * PAGE:(page + 1) * PAGE]:
                        idx = s["idx"]
                        path = projects.sentence_path(name, s)
                        with gr.Row(equal_height=True, elem_classes="bv-row"):
                            label = {"pending": "belum", "generated": "sudah", "ok": "OK"}[s["status"]]
                            gr.Markdown(f"**{idx:03d}**  \n{label}", elem_classes="bv-idx", min_height=0)
                            txt = gr.Textbox(s["text"], show_label=False, lines=2, scale=5, interactive=True)
                            if path and s["status"] != "pending":
                                aud = gr.Audio(str(path), type="filepath", interactive=False, show_label=False, scale=3)
                            else:  # not an empty gr.Audio: on re-render Gradio keeps its old audio
                                with gr.Column(scale=3, min_width=160):
                                    aud = gr.Markdown("Belum ada audio — **Generate** atau **Ulang**.",
                                                      elem_classes="bv-hint", min_height=0)
                            with gr.Column(scale=1, min_width=110):
                                ok = gr.Checkbox(s["status"] == "ok", label="OK",
                                                 interactive=s["status"] != "pending")
                                again = gr.Button("Ulang", size="sm")
                        txt.blur(lambda t, tk, idx=idx: h_save_sentence(name, idx, t, tk), [txt, sen_tick], sen_tick)
                        ok.input(lambda v, idx=idx: h_set_ok(name, idx, v), ok, None).then(
                            project_summary, project_dd, proj_md)
                        _busy_chain(again, "Ulang", "…", lambda tk, idx=idx: h_regenerate(name, idx, tk),
                                    sen_tick, sen_tick, [aud], after=(project_summary, project_dd, proj_md))
                    with gr.Row():
                        prev_b = gr.Button("← Sebelumnya", size="sm", interactive=page > 0)
                        gr.Markdown(f"Halaman {page + 1} dari {pages}", elem_classes="bv-hint")
                        next_b = gr.Button("Berikutnya →", size="sm", interactive=page < pages - 1)
                    prev_b.click(lambda: page - 1, None, sen_page)
                    next_b.click(lambda: page + 1, None, sen_page)

                with gr.Row(equal_height=True):
                    pause = gr.Slider(0.0, 1.5, value=0.4, step=0.05, label="Jeda antarkalimat (detik)", scale=3)
                    merge_btn = gr.Button("Gabungkan → WAV", variant="primary", scale=1)
                final_audio = gr.Audio(label="Pidato final (48 kHz)", type="filepath", interactive=False)
                merge_md = gr.Markdown()
                with gr.Accordion("Pengaturan lanjutan", open=False):
                    cfg = gr.Slider(1.0, 5.0, value=2.0, step=0.1, label="cfg_value",
                                    info="Lebih tinggi = lebih patuh pada teks dan referensi; terlalu tinggi terdengar tegang.")
                    steps = gr.Slider(5, 30, value=10, step=1, label="inference_timesteps",
                                      info="Lebih banyak = sedikit lebih halus, tetapi lebih lambat.")

        # ---------- wiring ----------
        def on_profile(name):
            return profile_summary(name), *reference_view(name), 0

        def refresh_all(name, proj):
            names, pnames = profiles.list_profiles(), projects.list_projects()
            name = name if name in names else None
            proj = proj if proj in pnames else None
            return gr.update(choices=names, value=name), gr.update(choices=pnames, value=proj)

        prof_outputs = [prof_md, ref_md, ref_audio, seg_page]
        new_btn.click(h_create_profile, [new_name, new_notes, new_file], [profile_dd, prof_md])
        profile_dd.change(on_profile, profile_dd, prof_outputs)
        refresh_btn.click(refresh_all, [profile_dd, project_dd], [profile_dd, project_dd])
        _busy_chain(seg_btn, "Potong otomatis", "Memotong…", h_segment, [profile_dd, seg_tick, reseg],
                    [seg_tick, seg_page], [prof_md],
                    after=(lambda n: (*on_profile(n), False), profile_dd, [*prof_outputs, reseg]))
        _busy_chain(asr_btn, "Buat draf transkrip", "Mentranskripsi…", h_transcribe, [profile_dd, seg_tick],
                    seg_tick, [prof_md], after=(on_profile, profile_dd, prof_outputs))
        seg_tick.change(refresh_profile_panels, profile_dd, [prof_md, ref_md, ref_audio])

        proj_btn.click(h_create_project, [proj_name, proj_profile, proj_text], [project_dd, proj_md])
        for ev in (profile_dd.change, speech_tab.select, demo.load):
            ev(new_project_profile_view, [profile_dd, proj_profile], proj_profile)
        project_dd.change(project_profile_view, project_dd, proj_prof_dd)
        speech_tab.select(project_profile_view, project_dd, proj_prof_dd)
        proj_prof_dd.input(h_set_project_profile, [project_dd, proj_prof_dd, sen_tick],
                           [proj_md, lora_cb, ckpt_dd, sen_tick]).failure(
            project_profile_view, project_dd, proj_prof_dd)
        project_dd.change(lambda n: (project_summary(n), 0, *h_project_settings(n), None, ""),
                          project_dd, [proj_md, sen_page, pause, cfg, steps, final_audio, merge_md])
        _busy_chain(gen_btn, "Generate semua kalimat", "Membuat suara…", h_generate_all, [project_dd, sen_tick],
                    sen_tick, [proj_md], after=(project_summary, project_dd, proj_md))
        merge_btn.click(h_merge, [project_dd, pause], [final_audio, merge_md])
        project_dd.change(lora_view, project_dd, [lora_cb, ckpt_dd])
        speech_tab.select(lora_view, project_dd, [lora_cb, ckpt_dd])
        lora_cb.input(h_lora_settings, [project_dd, lora_cb, ckpt_dd], None)
        ckpt_dd.input(h_lora_settings, [project_dd, lora_cb, ckpt_dd], None)

        train_outputs = [train_md, train_log, runs_table, train_timer, stop_btn, resume_btn]

        def on_train_profile(name):
            return train_data_summary(name), *train_view(name), run_choices(name)

        profile_dd.change(on_train_profile, profile_dd, [train_data_md, *train_outputs, del_run])
        train_tab.select(on_train_profile, profile_dd, [train_data_md, *train_outputs, del_run])
        del_btn.click(h_delete_run, [profile_dd, del_run, del_ok], train_outputs).success(
            lambda n: (run_choices(n), False), profile_dd, [del_run, del_ok])
        train_timer.tick(train_view, profile_dd, train_outputs, show_progress="hidden")
        _busy_chain(train_btn, "Latih (run baru)", "Menyiapkan…", h_train_start,
                    [profile_dd, iters, every, lr, rank], train_outputs, [train_md],
                    after=(run_choices, profile_dd, del_run))
        stop_btn.click(h_train_stop, profile_dd, train_outputs)
        # Not _busy_chain: its restore would re-enable "Lanjutkan" after train_view disabled it for the
        # now-running run. Only a failure gives the button back.
        resumed = resume_btn.click(lambda: gr.update(interactive=False), None, resume_btn, queue=False).then(
            h_train_resume, profile_dd, train_outputs, show_progress="full", show_progress_on=[train_md], **GPU)
        resumed.failure(lambda: gr.update(interactive=True), None, resume_btn, queue=False)
        cfg.release(h_settings, [project_dd, cfg, steps], None)
        steps.release(h_settings, [project_dd, cfg, steps], None)

        demo.load(refresh_all, [profile_dd, project_dd], [profile_dd, project_dd])
    return demo


def launch(share: bool = False, port: int = 7860, password: str | None = None):
    """With a password, the (public) link asks for username `bali` + that password."""
    storage.root().mkdir(parents=True, exist_ok=True)
    build_app().queue(default_concurrency_limit=1).launch(
        share=share,
        server_port=port,
        auth=("bali", password) if password else None,
        theme=THEME,
        css=CSS,
        allowed_paths=[str(storage.root())],
    )
