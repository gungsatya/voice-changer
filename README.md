# BaliVoice — Kloning Suara & Logat Bahasa Bali (VoxCPM2 + Gradio + Colab)

BaliVoice mengubah satu rekaman pidato berbahasa Bali menjadi **profil suara**. Dengan profil
itu Anda bisa membuat pidato bahasa Bali baru hanya dengan mengetik teks. Semuanya berjalan di
**Google Colab**, dan semua data tersimpan di **Google Drive** (`MyDrive/BaliVoice/`).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gungsatya/voice-changer/blob/claude/sleepy-dirac-ipqwp2/BaliVoice.ipynb)

## Cara menjalankan

1. Buka `BaliVoice.ipynb` di Colab (tombol di atas).
2. **Runtime → Change runtime type → GPU**, lalu pilih **L4** atau **A100** (Colab Pro).
3. **Runtime → Run all**, lalu izinkan akses Google Drive.
4. Buka link `https://….gradio.live` yang muncul di sel terakhir.

Link berlaku selama sesi Colab hidup. Kalau sesi putus, cukup **Run all** lagi: Anda mendapat
link baru, dan data Anda tetap ada di Drive.

**Password (disarankan).** Link `gradio.live` bisa dibuka siapa pun yang memilikinya, termasuk
rekaman Anda di Drive. Cara paling aman: di Colab buka panel **Secrets** (ikon kunci di kiri),
tambahkan `BALIVOICE_PASSWORD`, lalu nyalakan *Notebook access*. Password itu tidak tampil di layar
dan tidak ikut tersimpan di notebook. Cara cepat: isi kolom **PASSWORD** di sel terakhir (tampil di
layar — hindari saat berbagi layar). Aplikasi lalu meminta login dengan pengguna `bali` dan password itu.

## Untuk demo

1. Pakai GPU **L4** atau **A100**, lalu **Run all**. Sel 3 butuh beberapa menit di sesi pertama.
2. Siapkan sebelum demo: profil yang sudah dipotong, dikoreksi, dan dilatih, serta satu proyek
   pidato yang sudah di-generate. Pelatihan dan unduhan model pertama terlalu lama untuk ditunggu
   di depan penguji.
3. Alur yang ditunjukkan:
   - **1 · Siapkan Data:** segmen, transkrip hasil koreksi, klip referensi.
   - **2 · Latih:** tabel run, loss, dan checkpoint. Boleh mulai run singkat (100 iterasi) untuk
     menunjukkan progres langsung, lalu **Hentikan**. Run singkat itu menjadi checkpoint terbaru, dan
     proyek baru memakai checkpoint terbaru secara default — jadi setelah demo pelatihan, pilih
     checkpoint run yang bagus di langkah 3, atau hapus run singkat lewat **Kelola run**.
   - **3 · Buat Pidato:** putar satu kalimat dengan **Pakai LoRA** aktif dan nonaktif sebagai
     perbandingan, tekan **Ulang** pada satu kalimat, lalu **Gabungkan → WAV**.
4. Selesai demo: **Runtime → Disconnect and delete runtime** supaya compute unit tidak terus
   terpakai. Data tetap di Drive.

## Alur kerja

### 1 · Siapkan Data
1. **Profil baru:** isi nama profil, catatan logat (opsional), dan unggah rekaman pidato
   (WAV/MP3/M4A). Rekaman 10–15 menit dengan satu pembicara adalah yang ideal.
2. **Potong otomatis:** rekaman dipotong di jeda menjadi segmen 3–15 detik.
3. **Buat draf transkrip:** Meta Omnilingual ASR (`ban_Latn`) menulis draf teks bahasa Bali
   untuk setiap segmen.
4. **Koreksi:**
   - dengarkan setiap segmen dan perbaiki teksnya persis seperti yang diucapkan;
   - hilangkan centang **Pakai** untuk segmen yang berisi tepuk tangan, musik, atau suara orang lain;
   - semua perubahan tersimpan otomatis ke Drive.
5. **Klip referensi:** aplikasi memilihkan satu segmen yang jelas (5–15 detik). Ganti dengan
   **Jadikan referensi** kalau ada yang lebih baik. Klip ini menentukan warna suara hasil.

### 2 · Latih
Tab ini melatih **LoRA** VoxCPM2 dari segmen yang dicentang **Pakai** dan sudah bertranskrip,
supaya pelafalan dan logat bahasa Bali melekat pada model.

1. **Cek data latih** di bagian atas tab. Minimal 20 segmen dan 3 menit; 5 menit lebih baik.
2. **Jumlah iterasi** (default 500) dan **Simpan checkpoint setiap** (default 100). Dengan data
   ±10 menit, 500 iterasi sudah melihat seluruh data ratusan kali.
3. Tekan **Latih (run baru)**. Model VoxCPM2 di memori GPU dilepas dulu, lalu pelatihan berjalan
   di latar belakang. Status, loss, dan log diperbarui setiap 5 detik.
4. Status menampilkan langkah, loss, dan **perkiraan sisa waktu**. **Hentikan** menyimpan checkpoint langkah saat itu. **Lanjutkan run terakhir** melanjutkan dari
   sana, juga setelah sesi Colab terputus (jalankan ulang notebook, pilih profil, buka tab 2).
5. Selama pelatihan berjalan, transkripsi, pemotongan, dan generate dikunci karena GPU dipakai.

**Memilih checkpoint dengan telinga:** checkpoint terakhir belum tentu yang terbaik; dengan data
sedikit, model bisa mulai "menghafal" rekaman. Di langkah 3, centang **Pakai LoRA**, pilih
checkpoint, lalu **Ulang** 2–3 kalimat yang sama untuk tiap checkpoint dan bandingkan. Matikan
**Pakai LoRA** untuk mendengar hasil tanpa pelatihan sebagai pembanding.

**Ruang Drive:** setiap checkpoint berisi bobot LoRA, sekitar 72 MB untuk rank 32 (diukur dengan VoxCPM2 sungguhan; rank 16 kira-kira setengahnya). File optimizer
hanya disimpan di checkpoint terbaru dan di `latest/`, untuk melanjutkan. Hapus run yang tidak
dipakai lewat **Kelola run → Hapus run** (dengan konfirmasi) bila ruang menipis. Proyek yang
memakai checkpoint dari run itu otomatis pindah ke checkpoint terbaru yang tersisa.

Kalau pelatihan **gagal** (misalnya GPU kehabisan memori di L4), log terakhir tampil di tab ini.
Coba runtime A100, atau kecilkan **LoRA rank** di **Lanjutan**.

### 3 · Buat Pidato
1. **Proyek baru:** pilih **Profil suara**, lalu tempel teks pidato. Teks dipecah otomatis per kalimat.
   Profil proyek bisa diganti nanti lewat **Profil suara proyek**; kalimat yang sudah dibuat kembali ke
   "belum" karena suaranya milik profil lama, dan LoRA mengikuti checkpoint profil baru.
2. **Pakai LoRA** dan **Checkpoint** (setelah ada hasil latihan di langkah 2): pilih checkpoint
   profil proyek ini. Mengganti checkpoint tidak mengubah kalimat yang sudah jadi; tekan **Ulang**
   untuk kalimat yang ingin dibuat ulang.
3. **Generate semua kalimat.** Setiap kalimat langsung tersimpan, jadi kalau proses terhenti,
   cukup tekan lagi.
4. Dengarkan per kalimat:
   - edit teks bila perlu;
   - tekan **Ulang** untuk versi lain;
   - centang **OK** untuk yang sudah bagus.
5. Atur **jeda antarkalimat**, lalu tekan **Gabungkan → WAV**. Hasilnya `final.wav` (48 kHz) di
   `MyDrive/BaliVoice/projects/<nama>/`.

## Tips rekaman dan transkrip

- **Satu pembicara, ruang tenang.** Hindari musik, gamelan, kendaraan, dan gema berlebihan.
  Segmen yang kotor sebaiknya tidak dipakai.
- **Transkrip harus persis.** Tulis setiap kata yang diucapkan, termasuk partikel dan pengisi
  (*nggih, inggih, titiang, puniki, ampun, sampun, nah*), kata berulang, dan salah ucap.
  Transkrip yang tidak cocok adalah penyebab utama hasil yang kacau.
- **Ejaan konsisten.** Pilih satu ejaan untuk tiap kata (misalnya selalu *titiang*), supaya
  pelatihan LoRA nanti belajar dari data yang rapi.
- **Teks pidato baru:** gunakan tanda baca biasa. Kalimat yang sangat panjang dipecah otomatis
  di koma.

## Pemecahan masalah

| Gejala | Penyebab dan solusi |
|---|---|
| Sel 3 berhenti dengan `GAGAL: lingkungan ASR …` | Instalasi Omnilingual ASR rusak. Jalankan ulang sel 3; lingkungan `/content/asr-env` dihapus dan dipasang ulang. Kalau tetap gagal, salin pesan di bawah "Detail" untuk dilaporkan. |
| "GPU kehabisan memori" saat generate | Pelatihan atau proses lain masih memakai GPU. Hentikan pelatihan di langkah 2, atau **Runtime → Restart session** lalu jalankan sel 4. |
| "Pelatihan butuh GPU" | Runtime Colab tanpa GPU. **Runtime → Change runtime type → GPU** (L4 atau A100), lalu **Run all**. Skrip pelatihan VoxCPM hanya berjalan di GPU CUDA. |
| Pelatihan **gagal** dengan `CUDA out of memory` di log | L4 tidak cukup. Pakai A100, atau kecilkan **LoRA rank** (16 atau 8) di **Lanjutan**. |
| Link `gradio.live` tidak bisa dibuka | Sesi Colab berhenti atau link sudah kedaluwarsa. Jalankan sel 4 lagi untuk link baru. |
| "Google Drive tidak bisa dibaca/ditulis" | Koneksi Drive di Colab terputus. Pilih **Runtime → Restart session**, lalu **Run all** (Drive disambung ulang; data tetap aman). |
| "Gagal: …" dengan pesan jaringan/HTTP saat generate atau Latih pertama | Unduhan model dari Hugging Face terganggu. Tunggu sebentar lalu coba lagi. |
| Sesi Colab mati saat pelatihan | Jalankan notebook lagi, pilih profil, buka **2 · Latih**: run tampil **dihentikan**. Tekan **Lanjutkan run terakhir**; model dasar diunduh ulang bila perlu. |
| "Pelatihan sedang berjalan — hentikan dulu" | Satu GPU dipakai bergantian: transkripsi, pemotongan, dan generate menunggu sampai pelatihan dihentikan atau selesai. |
| Warning Colab "connected to a GPU runtime, but not utilizing the GPU" | Hanya pemberitahuan saat aplikasi menganggur; GPU dipakai saat transkripsi, generate, dan pelatihan. |

## Struktur data di Drive

```
MyDrive/BaliVoice/
  profiles/<profil>/   profile.json, source.wav, segments/*.wav, segments.json
    lora/run_001/      run.json, config.yaml, manifest.jsonl, train.log, process.log,
                       step_0000100/ … (checkpoint), latest/ (untuk melanjutkan)
  projects/<proyek>/   project.json, sentences/*.wav, final.wav
```

## Pengembangan

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest -q
```

Pengujian memakai model tiruan, jadi tidak butuh GPU. Struktur kode:
- `balivoice/`: paket aplikasi.
- `balivoice/vendor/train_voxcpm_finetune.py`: skrip pelatihan VoxCPM tag `2.0.3` (Apache-2.0),
  disalin apa adanya karena versi di branch `main` VoxCPM tidak cocok dengan pip `voxcpm==2.0.3`.
- `scripts/setup_colab.sh`: instalasi di Colab. Omnilingual ASR dipasang di virtualenv
  terpisah, `/content/asr-env`.

**Yang sudah diuji dengan model VoxCPM2 sungguhan (di CPU, tanpa GPU):** generate dan kloning
dari klip referensi; checkpoint LoRA yang ditulis oleh fungsi simpan skrip pelatihan dimuat
oleh mesin generate (rank 32 terbaca dari `lora_config.json`), LoRA mati menghasilkan suara yang
identik dengan model dasar, dan LoRA nyala lagi memberi hasil yang sama; alur proyek (generate,
ulang dengan seed baru, gabungkan) berjalan dengan checkpoint itu. Pelatihan LoRA sungguhan lewat
aplikasi juga berjalan (4 langkah, 4 segmen): loss terbaca dari log, checkpoint tersimpan dan
dipangkas, **Hentikan** menyimpan lalu berstatus "dihentikan", **Lanjutkan** meneruskan sampai
"selesai", dan checkpoint hasil latihan dipakai untuk generate. Catatan: di CPU, skrip pelatihan
VoxCPM hanya bisa jalan dengan penyesuaian khusus uji (model bf16, tanpa autocast CUDA), karena skrip
aslinya khusus GPU CUDA. Di Colab skrip dipakai apa adanya; kecepatan dan memori GPU belum diukur.

Untuk menjalankan lokal, set `BALIVOICE_ROOT` ke folder data, lalu jalankan
`python -m balivoice --port 7860`. Tambahkan `--password …` (atau env `BALIVOICE_PASSWORD`) untuk
meminta login.

## Etika

Gunakan hanya rekaman orang yang sudah memberi izin suaranya dikloning. Lisensi VoxCPM
(Apache-2.0) secara tegas melarang penggunaan untuk peniruan identitas, penipuan, atau
disinformasi.
