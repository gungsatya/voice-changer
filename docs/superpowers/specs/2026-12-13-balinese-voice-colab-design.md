# Desain: BaliVoice — Kloning Suara & Logat Bahasa Bali di Google Colab

Tanggal: 2026-12-13 · Status: menunggu persetujuan (pertanyaan builder sudah dijawab)

## 1. Maksud dan alasannya

Pengguna punya satu rekaman WAV pidato berbahasa Bali, sedikit lebih dari 12 menit, satu
pembicara, tanpa naskah. Pengguna ingin:

1. mengambil **warna suara dan logat** pembicara itu menjadi sebuah **profil suara** yang
   tersimpan dan bisa dipakai ulang;
2. memakai profil itu untuk membuat **pidato bahasa Bali baru (sekitar 5 menit)** hanya
   dengan mengetik teks bahasa Bali.

Ini untuk **tugas akhir mata kuliah *Practical Data Science***. Yang dinilai adalah *sejauh mana
aplikasi ini bisa dibuat dan berfungsi*. **Tidak diperlukan evaluasi terukur** (tanpa metrik,
tanpa perbandingan formal).

**Pengguna sendiri yang mendemokan aplikasi**, di akun Colab Pro miliknya dan dengan rekamannya
sendiri. Tidak perlu profil contoh atau jalur demo untuk penguji. **Tenggat: sebelum Rabu,
16 Desember 2026** (desain ditulis Minggu, 13 Desember).

Lingkungan: **Google Colab Pro**. Semua masukan dan hasil disimpan di **Google Drive**.
Antarmuka **Gradio** dibuka lewat link sementara yang dicetak notebook.

### Fakta teknis yang membentuk desain ini

- **VoxCPM2** (OpenBMB, 2B parameter, keluaran 48 kHz, Apache-2.0) mendukung 30 bahasa.
  **Bahasa Indonesia termasuk, bahasa Bali tidak.** Tanpa pelatihan, pelafalannya cenderung
  terdengar seperti bahasa Indonesia. Untuk bahasa di luar daftar, README VoxCPM menyarankan
  fine-tuning; LoRA dengan 5–10 menit audio disebut cukup untuk adaptasi.
- **Meta Omnilingual ASR** mendukung bahasa Bali (`ban_Latn` ada di
  `src/omnilingual_asr/models/wav2vec2_llama/lang_ids.py`). Model CTC/LLM-nya hanya menerima
  audio **< 40 detik** per panggilan. Akurasinya untuk bahasa Bali belum diuji, jadi hasilnya
  diperlakukan sebagai **draf** yang dikoreksi pengguna.
- Pelatihan VoxCPM (`scripts/train_voxcpm_finetune.py`, config `conf/voxcpm_v2/voxcpm_finetune_lora.yaml`):
  - manifest `.jsonl` dengan kolom `audio` (path) dan `text`, plus opsional `ref_audio`, `duration`;
  - sample rate encoder 16 kHz;
  - otomatis **melanjutkan** dari `save_path/latest`, dan menyimpan checkpoint saat menerima SIGINT/SIGTERM;
  - menulis `lora_weights.safetensors` dan `lora_config.json`.
- Inferensi dengan LoRA:
  - `VoxCPM.from_pretrained("openbmb/VoxCPM2", lora_weights_path=<dir>)`;
  - lalu `load_lora()`, `unload_lora()`, dan `set_lora_enabled(bool)` untuk mengganti atau mematikan LoRA tanpa memuat ulang model;
  - mode *ultimate cloning*: `prompt_wav_path` + `prompt_text` + `reference_wav_path`.
- Lisensi VoxCPM melarang peniruan identitas, penipuan, dan disinformasi. Pengguna perlu
  persetujuan pembicara dalam rekaman. Aplikasi menampilkan pengingat singkat; tidak ada mekanisme teknis.

## 2. Tujuan, non-tujuan, anti-tujuan

**Tujuan**
- Dari satu WAV panjang: potong otomatis → draf transkrip otomatis → pengguna mengedit →
  latih LoRA → profil siap pakai.
- Dari teks bahasa Bali sekitar 5 menit: generate per kalimat → dengar, edit, dan **generate ulang
  per kalimat** → **gabungkan** semuanya menjadi satu WAV.
- Mendukung **banyak profil**. Satu profil = satu pembicara.
- Seluruh alur dijalankan dari **satu notebook Colab** ("Run all") yang mencetak link Gradio.
- Semua data persisten di Drive. Sesi Colab yang terputus tidak menghilangkan hasil edit, checkpoint, atau proyek pidato.
- UI **bahasa Indonesia**, bersih, minimalis, intuitif.

**Non-tujuan**
- Evaluasi terukur (similarity, CER/WER, MOS, grafik perbandingan).
- Aplikasi lokal / Windows. Aplikasi lama di repo **dihapus dan diganti seluruhnya**.
- Voice conversion real-time (suara ke suara).
- Multi-pengguna, login, deployment permanen.
- Full fine-tuning (SFT).

**Anti-tujuan** (gagal walau "jalan")
- Hasil edit transkrip pengguna hilang karena sesi Colab putus atau browser di-refresh.
- Pengguna harus menyunting kode atau path untuk memakai aplikasi.
- Satu tahap yang gagal (misalnya pelatihan) membuat aplikasi tak bisa menghasilkan suara sama sekali.
  Karena itu ada sakelar **tanpa LoRA** sebagai cadangan.
- Pidato 5 menit harus diulang total hanya karena satu kalimat buruk.

## 3. Batasan

- GPU Colab Pro: L4 (24 GB) atau A100 diharapkan. T4 (16 GB, tanpa bf16 native) mungkin berjalan
  lebih lambat atau tidak muat untuk pelatihan. Aplikasi mendeteksi GPU dan memberi peringatan bila T4. Dukungan penuh T4 di luar cakupan,
karena demo memakai Colab Pro pengguna.
- Hanya satu GPU. Model ASR, proses pelatihan, dan model generate **tidak boleh** memakan VRAM
  bersamaan: model sebelumnya harus dilepas sebelum tahap berikutnya.
- Omnilingual ASR (berbasis fairseq2) **mungkin bentrok** versi PyTorch dengan VoxCPM.
  *(Keputusan builder/Claude)* Karena uji GPU sungguhan mahal dan lambat, ASR **selalu** dijalankan
  di **virtualenv terpisah** sebagai subprocess yang menulis hasil ke file JSON, tanpa menunggu bukti
  bentrok. Proses yang selesai otomatis melepaskan VRAM-nya.
- Link `gradio.live` bersifat sementara. Semua state harus bisa dipulihkan dari Drive saat app dimulai ulang.
- Drive yang di-mount di `/content/drive` lambat untuk I/O kecil yang sangat banyak. Tulis file utuh
  secara atomik (tulis ke `.tmp` lalu rename), jangan append per baris ke Drive.
- Di lingkungan pengembangan ini GPU tidak tersedia. Logika diuji dengan model tiruan. Uji dengan
  model sungguhan dilakukan di Colab, oleh pengguna atau lewat Colab CLI bila memungkinkan.

### Urutan pembangunan karena tenggat

Bangun bertahap. Setiap tahap harus meninggalkan versi yang bisa didemokan:

1. **Tahap 1:** notebook + Drive + Langkah 1 (potong, ASR, editor) + Langkah 3 tanpa LoRA
   (generate per kalimat, ulang, gabungkan). Aplikasi sudah bisa didemokan di titik ini.
2. **Tahap 2:** Langkah 2 (pelatihan LoRA, hentikan/lanjutkan, pemilih checkpoint) dan sakelar
   LoRA di Langkah 3.
3. **Tahap 3:** pemolesan tampilan dan README.

## 4. Pendekatan yang dipertimbangkan

| | Pendekatan | Untung-rugi |
|---|---|---|
| **A (dipilih)** | **LoRA + klip referensi.** LoRA dilatih dari segmen hasil edit. Saat generate: LoRA aktif + *ultimate cloning* dengan klip referensi terbaik. | LoRA mengajarkan pelafalan dan logat bahasa Bali; klip referensi menjaga warna suara. Artefak puluhan MB per profil. Ini jalur yang disarankan VoxCPM untuk bahasa di luar daftar. Sakelar "tanpa LoRA" (= pendekatan C) menjadi cadangan. |
| B | Full fine-tuning | Perlu A100, file beberapa GB per profil, risiko overfitting tinggi dengan 12 menit data. Ditolak. |
| C | Tanpa pelatihan (zero-shot) | Cepat, tapi pelafalan cenderung bahasa Indonesia dan tidak memenuhi permintaan "training". Dipakai hanya sebagai sakelar cadangan di dalam A. |

Draf transkrip: **Omnilingual ASR** dipilih. Whisper tidak mendukung bahasa Bali. Gemini
memerlukan API key berbayar.

**Pengguna memilih A.**

## 5. Desain

### 5.1 Notebook dan cara menjalankan

`BaliVoice.ipynb` di root repo. Pengguna membukanya di Colab dan menekan "Run all". Sel-selnya:

1. Cek GPU (tampilkan jenisnya; peringatan bila T4 atau tanpa GPU).
2. Mount Google Drive dan buat `MyDrive/BaliVoice/` bila belum ada.
3. Clone repo (atau `git pull` bila sudah ada di `/content`) lalu instal dependensi, termasuk
   lingkungan ASR terpisah bila diperlukan. Sel ini idempoten: menjalankannya ulang tidak merusak apa pun.
4. Jalankan aplikasi dengan `share=True`, lalu cetak link `*.gradio.live` dengan jelas.

Model (VoxCPM2 dan ASR) diunduh dari Hugging Face atau server Meta saat pertama kali dipakai.
Cache model di Drive agar sesi berikutnya tidak mengunduh ulang adalah pilihan builder; lihat §6.

### 5.2 Struktur data di Drive

```
MyDrive/BaliVoice/
  profiles/<nama_profil>/
    profile.json          nama, catatan, tanggal, status tahap, klip referensi terpilih
    source.wav            rekaman asli
    segments/0001.wav …   potongan 16 kHz mono
    segments.json         per segmen: id, file, mulai/selesai, durasi, teks_asr, teks (hasil edit), pakai (bool)
    lora/run_001/ …       satu folder per sesi pelatihan = save_path VoxCPM
                          (latest/, step_XXXX/, train.log, config.yaml, manifest.jsonl)
  projects/<nama_proyek>/
    project.json          profil, checkpoint, sakelar LoRA, jeda, daftar kalimat
                          (teks, seed, file, status ok/belum)
    sentences/0001.wav …
    final.wav             hasil gabungan
```

Nama profil dan proyek divalidasi (huruf, angka, `_`, `-`) agar tidak bisa keluar dari folder.
Semua JSON ditulis secara atomik.

### 5.3 Langkah 1 — Siapkan Data

1. **Buat profil:** isi nama, catatan logat/daerah (opsional), dan unggah WAV. Format lain yang
   dibaca librosa/ffmpeg juga boleh. Simpan sebagai `source.wav`.
2. **Potong otomatis:**
   - VAD (mis. Silero VAD) mendeteksi bagian bersuara;
   - potongan digabung atau dipecah menjadi segmen **3–15 detik**, dipotong di jeda;
   - segmen > 15 detik dipecah di titik paling sunyi;
   - normalisasi loudness, simpan 16 kHz mono.
   - Target untuk 12 menit: ±60–120 segmen.
3. **Draf transkrip:** Omnilingual ASR dengan bahasa `ban_Latn` dijalankan per segmen (semuanya
   < 40 detik). Progres ditampilkan. Hasilnya disimpan ke `teks_asr` dan disalin ke `teks`.
   Setelah selesai, model ASR dilepas dari GPU.
4. **Editor transkrip:**
   - satu baris per segmen: putar audio, edit teks, centang/hapus centang "pakai";
   - total durasi yang dipakai selalu terlihat, dengan peringatan bila < 5 menit;
   - setiap perubahan disimpan ke `segments.json` di Drive; tidak ada tombol simpan yang bisa terlupa;
   - segmen yang teksnya kosong otomatis tidak dipakai;
   - karena ada ±100 baris, tampilan boleh dipaginasi.
5. **Klip referensi:** aplikasi mengusulkan satu segmen 5–15 detik yang dipakai, dengan teks tidak
   kosong. Pengguna bisa menggantinya dengan segmen lain. Klip ini dan teksnya menjadi
   `reference_wav_path`/`prompt_wav_path` dan `prompt_text` saat generate.

### 5.4 Langkah 2 — Latih

- Tombol **Latih**:
  - bangun `manifest.jsonl` dari segmen yang dipakai (`audio` path absolut, `text`);
  - tulis `config.yaml` dari template LoRA VoxCPM2 dengan path ke Drive;
  - lepas model generate dari GPU;
  - jalankan `train_voxcpm_finetune.py` sebagai **subprocess**.
- UI menampilkan langkah ke-n dari N, loss terakhir, perkiraan sisa waktu, dan ekor log.
  Tampilan ini diperbarui berkala dan tetap benar setelah browser di-refresh, karena dibaca dari
  status proses dan `train.log`.
- Tombol **Hentikan** mengirim SIGINT; skrip VoxCPM menyimpan checkpoint.
- *(Keputusan builder/Claude)* **Latih** selalu membuat **run baru** `lora/run_NNN/` dengan
  manifest dan config miliknya sendiri. Run lama tidak pernah ditimpa atau dihapus otomatis,
  sehingga proyek pidato yang menunjuk ke checkpoint lama tetap berfungsi, dan mengubah rank atau
  learning rate tidak bentrok dengan checkpoint lama.
- **Lanjutkan** hanya muncul untuk run terakhir yang belum mencapai jumlah iterasinya. Ia menjalankan
  ulang skrip dengan `save_path` dan config run itu, sehingga VoxCPM melanjutkan dari `latest/`.
  Ini juga jalan pemulihan bila sesi Colab putus.
- Run bisa dihapus manual (dengan konfirmasi) bila Drive penuh.
- Pengaturan dasar terlihat: jumlah iterasi. Pengaturan lanjutan dalam accordion: learning rate,
  rank LoRA, interval simpan.
- Checkpoint disimpan berkala (mis. setiap 250 langkah) agar pengguna bisa memilih checkpoint yang
  terdengar paling baik. Ini penting karena 12 menit data mudah overfit dan tidak ada evaluasi otomatis.

### 5.5 Langkah 3 — Buat Pidato

1. Pilih profil, checkpoint (daftar `run_NNN / step_XXXX`, default: checkpoint terakhir dari run terbaru), dan sakelar **Pakai LoRA** (default aktif bila ada
   checkpoint; bila belum ada, otomatis nonaktif dengan keterangan). Beri nama proyek, lalu tempel teks.
2. **Pecah kalimat:** dipisah di `.`, `!`, `?`, dan baris baru. Kalimat sangat panjang (lebih dari
   ±200 karakter) dipecah lagi di koma.
3. **Generate semua:**
   - setiap kalimat di-generate dengan LoRA + *ultimate cloning*;
   - progres per kalimat ditampilkan, dan setiap hasil langsung disimpan ke `projects/<nama>/`;
   - bila dihentikan di tengah jalan, kalimat yang sudah jadi tidak hilang.
4. **Daftar kalimat:** per kalimat bisa putar, edit teks, **Ulang** (generate ulang dengan seed
   acak baru), dan tandai **OK**.
5. **Gabungkan:**
   - menyatukan semua kalimat secara berurutan dengan jeda yang bisa diatur (default 0,4 detik)
     dan fade pendek di sambungan;
   - menulis `final.wav` 48 kHz ke Drive dan menampilkan pemutar serta tombol unduh;
   - kalimat yang belum ditandai OK tidak memblokir penggabungan, tetapi jumlahnya ditampilkan
     sebagai peringatan.
6. Proyek yang tersimpan bisa dibuka lagi dari daftar proyek di sesi berikutnya.

Satu instance VoxCPM2 dimuat sekali dengan konfigurasi LoRA. Ganti profil atau checkpoint memakai
`load_lora()`. Sakelar memakai `set_lora_enabled()`. Satu pekerjaan GPU pada satu waktu (antrean
Gradio dengan concurrency 1). Pengaturan lanjutan (`cfg_value`, `inference_timesteps`) tersedia di
accordion dengan default VoxCPM (2.0, 10).

### 5.6 Tampilan

- Bahasa Indonesia.
- Tema terang yang bersih: satu warna aksen, tipografi tenang, banyak ruang kosong, tanpa emoji
  berlebihan.
- Di bagian atas: pemilih profil aktif dan tiga tab berurutan **1 · Siapkan Data → 2 · Latih → 3 · Buat Pidato**.
- Setiap tab menampilkan apa langkah berikutnya, misalnya "Belum ada checkpoint — latih dulu di
  langkah 2, atau generate tanpa LoRA".
- Pesan kesalahan dalam bahasa manusia (mis. "GPU kehabisan memori — coba hentikan pelatihan dulu"),
  bukan traceback.
- Pengingat persetujuan pembicara tampil sekali di tab pertama.

### 5.7 Pengujian

- Uji otomatis tanpa GPU, dengan model VoxCPM dan ASR tiruan:
  - penyimpanan/validasi profil dan proyek;
  - pemotongan (audio sintetis dengan jeda yang diketahui);
  - pembentukan manifest dan config;
  - pemecahan kalimat dan penggabungan dengan jeda;
  - pemulihan state dari Drive;
  - handler UI utama.
- Uji asap di Colab sungguhan: dilakukan pengguna atau lewat Colab CLI bila otentikasi dan jaringan
  memungkinkan. Bila gagal, log notebook dikirim balik untuk diperbaiki.

### 5.8 Perubahan pada repo

- Dihapus: `app.py`, `voice_manager.py`, `tts_engine.py`, dan `test_app.py` lama.
- `README.md` ditulis ulang: cara membuka notebook di Colab, alur tiga langkah, tips rekaman dan
  transkrip bahasa Bali, catatan etika.
- `requirements.txt` diperbarui.
- `PRD.md` (kosong) dibiarkan.

## 6. Diserahkan ke builder

Builder memutuskan, lalu mencatat keputusannya di rencana:
- tata letak modul/paket Python dan pin versi dependensi;
- parameter VAD yang persis;
- ukuran model Omnilingual ASR (CTC vs LLM, 300M–7B), dengan default yang muat di L4 dan fallback
  ke model lebih kecil bila VRAM kurang;
- default jumlah iterasi pelatihan dan interval checkpoint;
- apakah kolom `ref_audio` diisi klip referensi di manifest agar pelatihan meniru kondisi saat generate;
- apakah cache model disimpan di Drive;
- komponen Gradio untuk editor segmen dan daftar kalimat (mis. `@gr.render` dengan paginasi);
- cara memantau subprocess pelatihan.
