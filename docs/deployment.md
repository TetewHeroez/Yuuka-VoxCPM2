# Panduan dataset dan deployment Yuuka VoxCPM2

Setup dan eksperimen di PC saat ini sudah selesai. Untuk penggunaan sehari-hari, buka [Yuuka TTS Studio](studio.md); tidak perlu mengulang setup, mengunduh bobot, atau menjalankan training. [Struktur kode dan kompatibilitas path](architecture.md).

Jalankan contoh dari root proyek dengan Python 3.11. Struktur path sama di Windows dan Linux. Preprocessing, transkripsi, dan validasi berjalan di CPU. Siapkan lingkungan GPU untuk inferensi, benchmark zero-shot, dan training.

## Memindahkan workspace

Setelah clone, salin data dari workspace asal sesuai kebutuhan. Ukuran pada tabel mengikuti dataset yang dipakai dalam eksperimen proyek.

| Data lokal | Tujuan di clone | Kebutuhan |
| --- | --- | --- |
| `data/` utuh, sekitar 2,28 GB | `data/` | Melanjutkan preprocessing dan review. Termasuk kedua M4A, WAV master ASMR, dataset game, transkrip, 486 klip ASMR, 445 klip game, dan lembar review |
| Folder snapshot Whisper `medium`, sekitar 1,53 GB | `models/faster-whisper-medium/` | Transkripsi ASMR baru secara offline. Skrip dapat memakai `--model models/faster-whisper-medium` dengan direktori output baru |
| `experiments/audio_source_comparison/`, sekitar 33 MB | `experiments/audio_source_comparison/` | Arsip WAV, metrik, dan kunci A/B bila dibutuhkan. Laporan Markdown ikut clone |

Untuk ASMR, pertahankan `data/raw/asmr/Yuuka_ASMR.m4a`, WAV master, dan `data/transcripts/asmr/master_vad_asr/`. Ekspor manifest memeriksa identitas sumber utama dan WAV master. Dengan salinan `data/` lengkap, review dan ekspor bisa memakai draft serta klip yang sudah selesai.

Contoh salin `data/` dari drive transfer ke root clone baru di Windows. Sesuaikan path sumber dan pertahankan timestamp file untuk melanjutkan run lama. [Dokumentasi Robocopy](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/robocopy)

```powershell
robocopy "E:\Yuuka-VoxCPM2\data" ".\data" /E /COPY:DAT /DCOPY:DAT /R:2 /W:2
```

Robocopy melaporkan kegagalan dengan exit code 8 ke atas. Di Windows, snapshot Whisper yang digunakan untuk transkripsi proyek ada di `%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-medium\snapshots\08e178d48790749d25932bbc082711ddcfdfbc4f`. Salin keempat file di dalamnya ke `models/faster-whisper-medium/`, termasuk `model.bin`.

Buat `.venv` pada komputer tujuan dan jalankan preflight sebelum menyiapkan VoxCPM2. [Setup Python](../README.md#setup-python)

## 1. Dataset game

Sumber dataset suara dalam game dan direktori transkrip. [Blue Archive Voice Data di ModelScope](https://www.modelscope.cn/datasets/Kara251/blue-archive-voice-data/tree/master/transcripts)

PyAV dan NumPy tersedia melalui `requirements.txt`. Gunakan Python dari `.venv`. [Setup Python](../README.md#setup-python)

```sh
python scripts/prepare_game_dataset.py --dataset-root data audit
```

Audit membaca `raw/game/Hayase_Yuuka_JP.list` dan OGG di `raw/game/Hayase_Yuuka_JP/audios/` relatif terhadap dataset root. Hasilnya ada di `processed/game/`.

| Hasil | Isi |
| --- | --- |
| `audit.json` | Jumlah rekaman, kecocokan path, sample rate sumber, durasi, dan temuan QC |
| `inventory.csv` | Identitas klip, outfit, transkrip, SHA-256 sumber, durasi, serta indikator level, keheningan, dan clipping |
| `wav/` | Salinan mono PCM16 16 kHz untuk input VoxCPM2 |
| `review.csv` | Keputusan dari listening review yang diisi oleh reviewer |

Audit menandai frame di bawah −50 dBFS sebagai tenang, klip dengan bagian akhir tenang di atas 0,5 detik, dan sampel yang mendekati full scale. Persentil ke-10 RMS memberi konteks level bagian paling pelan. Dengarkan klip untuk membedakan noise, keheningan, fonem pelan, dan clipping. Salinan WAV mempertahankan batas waktu klip. Jalankan ulang audit untuk membangun ulang salinan tersebut. Encoder VoxCPM2 memakai 16 kHz dan decoder menghasilkan audio 48 kHz. [Panduan data VoxCPM](https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html)

Saat mengisi `review.csv`, salin `clip_id` dari inventaris dan cocokkan seluruh ucapan dengan teks. Isi `corrected_text` apabila transkrip dikoreksi atau baru dibuat dan gunakan `notes` untuk masalah kualitas atau sumber. Keputusan yang tersedia adalah `eligible` untuk kumpulan data yang dapat dibagi, `reference` untuk profil suara terpisah, `evaluation` untuk test holdout, dan `exclude` untuk klip yang dikeluarkan. Selama review belum selesai, biarkan baris belum diputuskan di luar CSV tersebut.

```sh
python scripts/prepare_game_dataset.py --dataset-root data export --seed 42
```

Export menulis `train.jsonl`, `val.jsonl`, `test.jsonl`, dan `references.json` ke `data/processed/game/manifests/`. Tiap baris training berisi `audio`, `text`, dan `duration`. Export menempatkan transkrip identik setelah normalisasi dalam split yang sama, dan meminta satu pilihan bila dua klip yang disetujui memiliki byte sumber identik. Saat memindahkan dataset, pertahankan posisi relatif antara `manifests/` dan `wav/`.

## 2. ASMR di CPU

- Sumber A, rekaman utama. [Bilibili BV1JU411F78r](https://www.bilibili.com/video/BV1JU411F78r/)
- Sumber B, rekaman pembanding. [Bilibili BV18G411p78j](https://www.bilibili.com/en/video/BV18G411p78j/)

Sumber utama adalah `raw/asmr/Yuuka_ASMR.m4a`. Skrip memakai WAV master pasangannya untuk menjaga timestamp. Path sumber, master kerja, dan draft transkripsi relatif terhadap dataset root. [Konfigurasi ASMR](../configs/asmr.json)

Gunakan `faster-whisper` dengan model lokal atau cache. Draft proyek memakai `faster-whisper 1.2.1` dan model `medium` pada CPU int8. Untuk transkripsi baru, `--model` menerima path model lokal. Opsi `--input` dapat mengganti master kerja, dan `--output-dir` menentukan direktori draft relatif terhadap dataset root.

```sh
python scripts/transcribe_asmr.py --dataset-root data --output-dir transcripts/asmr/master_vad --vad-only
python scripts/transcribe_asmr.py --dataset-root data --output-dir transcripts/asmr/pilot_300_480 --start 300 --end 480 --window-seconds 60 --model medium --threads 6 --beam-size 1
python scripts/transcribe_asmr.py --dataset-root data --output-dir transcripts/asmr/master_vad_asr --vad-filter --threads 6
```

Tanpa `--start` dan `--end`, rentang pemeriksaan mencakup WAV master. Gunakan direktori baru untuk konfigurasi baru. Ulangi perintah yang sama untuk melanjutkan run dari jendela yang sudah tersimpan. File `window_*.json` menyimpan timestamp segmen dan kata dalam detik dari awal master. `review.csv` merangkum draft. Simpan koreksi manusia dalam salinan terpisah. Dengarkan kembali batas segmen dan cek teks, terutama untuk bisikan, napas, dan jeda panjang. Mode `--vad-filter` mempercepat pengerjaan dengan melewati wilayah di luar deteksi dan bisa melewatkan bisikan pelan. Untuk mengecek wilayah tersebut, gunakan rentang `--start` dan `--end` tanpa filter di direktori baru, seperti pada pilot. Kandidat ASMR dikerjakan terpisah dari manifest rekaman game.

Pemeriksaan timebase membandingkan 13 cuplikan dua detik dari WAV master dan `Yuuka_ASMR.m4a` pada 1–6.792 detik. Pergeseran terukur terbesar adalah sekitar 13 ms. Pakai timestamp master untuk review ucapan dan koreksi batas secara manual jika pemotongan membutuhkan presisi lebih tinggi.

### Segmentasi dan manifest ASMR

Gunakan draft `master_vad_asr` dari master terpilih untuk membuat salinan klip mono PCM16 pada 16 kHz.

```sh
python scripts/prepare_asmr_dataset.py --dataset-root data segment
```

Periksa klip dan transkrip melalui `data/processed/asmr/inventory.csv` dan isi `review.csv` di folder yang sama. Gunakan `train`, `val`, `test`, atau `exclude` sebagai keputusan. Isi `corrected_text` jika teks perlu diperbaiki. Biarkan keputusan kosong untuk klip yang masih perlu diperiksa.

```sh
python scripts/prepare_asmr_dataset.py --dataset-root data export
```

Untuk percobaan khusus ASMR, berikan manifest terverifikasi dari `data/processed/asmr/manifests/` melalui `--train-manifest` dan `--val-manifest` saat menyiapkan training. Gunakan benchmark Jepang dan Indonesia saat mengevaluasi pengaruh adaptasi.

## 3. Preflight GPU dan instalasi

Mulai dengan inventaris perangkat tanpa dependensi tambahan. Jalankan perintah dari drive tempat model dan hasil eksperimen akan disimpan atau set `--disk-path` ke direktori yang sudah ada di drive tersebut.

```sh
python scripts/hardware_preflight.py --output experiments/voxcpm2/hardware-inventory.json
```

Periksa OS, RAM, ruang disk, GPU, VRAM, dan driver. Buat `.venv` dengan Python 3.11 melalui `python -m venv .venv` jika belum tersedia. Aktifkan dengan `.\.venv\Scripts\Activate.ps1` di PowerShell atau `source .venv/bin/activate` di Linux. Pasang PyTorch dan torchaudio yang cocok dengan OS dan GPU. Gunakan build CUDA yang sesuai driver untuk GPU NVIDIA. Pilih TorchCodec yang cocok dengan PyTorch tersebut dan pasang shared FFmpeg libraries sesuai panduan TorchCodec. [Pilihan instalasi PyTorch](https://pytorch.org/get-started/locally/) · [Instalasi TorchCodec](https://github.com/meta-pytorch/torchcodec#installing-torchcodec)

```sh
git clone --depth 1 --branch 2.0.3 https://github.com/OpenBMB/VoxCPM.git external/VoxCPM
git -C external/VoxCPM rev-parse HEAD
python -m pip install -r requirements-gpu.txt
python -m pip check
python -c "import torch, torchaudio, torchcodec, voxcpm, tensorboardX, yaml"
python scripts/hardware_preflight.py --probe-torch --output experiments/voxcpm2/hardware.json
```

Commit yang diharapkan adalah `19b6bf7590025418821a86dcb817504e0ad7e5df`. Gunakan hasil probe untuk memeriksa GPU yang terlihat melalui `torch.cuda` dan dukungan bfloat16. Preset training adalah titik awal untuk perangkat yang sudah diperiksa. Ukur konsumsi VRAM pada perangkat tersebut. Untuk ROCm, verifikasi kompatibilitas PyTorch dan TorchCodec. [Source VoxCPM pada commit yang dipakai](https://github.com/OpenBMB/VoxCPM/tree/19b6bf7590025418821a86dcb817504e0ad7e5df) · [Catatan kompatibilitas ROCm](https://voxcpm.readthedocs.io/en/latest/faq.html#wsl2-rocm-community-workaround)

Ambil checkpoint model setelah hardware dan ruang penyimpanan diperiksa.

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/VoxCPM2', revision='7936080b41163874f38610f46f438e2c0757f9fd', local_dir='models/VoxCPM2')"
python -m pip freeze > experiments/voxcpm2/requirements-resolved.txt
```

Simpan laporan hardware, versi lingkungan, konfigurasi, seed, dan output per run. Simpan audio sumber, salinan, bobot, serta hasil sintesis di penyimpanan lokal yang diizinkan proyek. [VoxCPM2 model card](https://huggingface.co/openbmb/VoxCPM2)

## 4. Inferensi dan benchmark

Perintah tanpa `--execute` memvalidasi input dan menampilkan rencana. Contoh baseline memakai 12 pasangan teks Jepang dan Indonesia, termasuk contoh matematika serta teks reaksi yang sama pada delapan gaya.

```sh
python scripts/generate_voxcpm2.py --model-dir models/VoxCPM2 --model-version openbmb/VoxCPM2@7936080b41163874f38610f46f438e2c0757f9fd --batch configs/benchmark.jsonl --output experiments/baseline
```

Jalankan baseline dengan `--execute` setelah preflight GPU. Untuk pembanding zero-shot, jalankan batch yang sama ke direktori berbeda dengan `--reference-wav` yang menunjuk ke klip Yuuka asli yang sudah didengarkan dan `--voice-profile yuuka_original`. Gunakan referensi yang sama untuk Jepang dan Indonesia. Jika tersedia, jalankan `vits_a0` dan `vits_a1` sebagai dua profil terpisah. [Catatan referensi VITS](vits-references.md)

Gunakan ID prompt, gaya, seed, dan parameter generasi yang sama saat membandingkan run. `language` adalah metadata `ja` atau `id`. Skrip menghasilkan WAV dan sidecar JSON berisi model, referensi, prompt, seed, dan pengaturan. Keluaran baseline disimpan pada semua tingkat kualitas.

## 5. LoRA dan full fine-tuning

Gunakan manifest train dan val yang sudah diekspor dari listening review. Perintah berikut hanya menampilkan rencana tanpa memuat model atau memakai GPU.

```sh
python scripts/train_voxcpm2.py --mode lora --model-dir models/VoxCPM2 --model-version openbmb/VoxCPM2@7936080b41163874f38610f46f438e2c0757f9fd --dataset-root data --run-dir experiments/lora-pilot
python scripts/train_voxcpm2.py --mode full --model-dir models/VoxCPM2 --model-version openbmb/VoxCPM2@7936080b41163874f38610f46f438e2c0757f9fd --dataset-root data --run-dir experiments/full-pilot
```

Pilih LoRA sebagai percobaan adaptasi pertama bila hasil benchmark zero-shot perlu peningkatan kemiripan suara. Setelah preflight dan persetujuan mode serta pengaturan training, tambahkan `--upstream-dir external/VoxCPM --preflight experiments/voxcpm2/hardware.json --execute`. Gunakan direktori run baru untuk tiap eksperimen. Trainer memakai satu GPU yang terlihat sebagai `cuda:0` dengan dukungan bfloat16 native. Mode full menggunakan jalur full fine-tuning bawaan versi ini, dengan AudioVAE dibekukan oleh trainer. [Trainer VoxCPM v2.0.3](https://github.com/OpenBMB/VoxCPM/blob/19b6bf7590025418821a86dcb817504e0ad7e5df/scripts/train_voxcpm_finetune.py)

Skrip membuat salinan manifest dengan path lokal PC di direktori run supaya dapat dibaca loader pada versi tersebut. Untuk menguji checkpoint LoRA, ulangi batch zero-shot dengan `--lora-dir` menunjuk ke direktori checkpoint. Untuk full fine-tuning, gunakan direktori checkpoint sebagai `--model-dir` dan ID checkpoint sebagai `--model-version`. Pertahankan referensi, prompt, seed, gaya, dan parameter inferensi dari baseline zero-shot.

## 6. Listening evaluation

Catat satu nilai 1–5 per aspek, per klip, dan per evaluator. Sertakan `run_id`, `prompt_id`, `language`, `evaluator`, dan `notes` agar sampel bisa ditelusuri ke WAV dan sidecar aslinya.

| Aspek | Dasar penilaian |
| --- | --- |
| Naturalness | Kelancaran, ritme, dan kealamian ucapan |
| Pronunciation / intelligibility | Kejelasan kata dan pengucapan istilah matematika |
| Speaker similarity | Kemiripan dengan identitas suara Yuuka pada referensi |
| Prosody / expression adherence | Kesesuaian intonasi, tempo, dan ekspresi dengan instruksi |

Pemilik proyek menjadi evaluator utama untuk kemiripan, ekspresi, dan naturalness bahasa Indonesia. Pemilik proyek melakukan review awal Jepang dan melibatkan penutur Jepang yang kompeten untuk review akhir bila tersedia. Laporkan tiap aspek per bahasa dan jumlah penilai. Target rilis adalah minimal **4/5 pada setiap aspek untuk masing-masing bahasa**. Klaim kelulusan bergantung pada hasil listening evaluation. Simpan baseline di semua skor.

Gunakan ASR CER untuk Jepang dan WER untuk Indonesia sebagai pendukung, dengan aturan normalisasi dan versi ASR tercatat. Skor kemiripan speaker otomatis, jika digunakan, juga dicatat per bahasa. Saat membandingkan adaptasi, periksa perubahan setiap aspek dan bahasa, terutama pelafalan Indonesia sesudah training dari data Jepang.

## Training reports

Sertakan grafik setelah run training dan evaluasi selesai: loss train/validation beserta komponennya, learning rate, gradient norm, peak CUDA memory, loss test sebelum/sesudah, serta diagnostik ASR per bahasa dan kondisi referensi. Gunakan titik log yang tersedia dan sebutkan interval pencatatannya; penurunan loss atau error ASR bukan persetujuan kualitas suara.

Untuk format benchmark LoRA utama saat ini, jalankan dari root repo menggunakan environment yang sudah terpasang:

```powershell
.venv\Scripts\python.exe scripts/plot_training_report.py `
  --run-dir experiments/voxcpm2/lora-main-20261211 `
  --evaluation-dir experiments/voxcpm2/zero-shot-readiness-20261211/lora-main-evaluation-20261211 `
  --output-dir experiments/voxcpm2/zero-shot-readiness-20261211/lora-main-evaluation-20261211/training-report
```

Pilih direktori output baru jika laporan sudah ada. Skrip menolak menimpa laporan dan tidak menjalankan training atau inferensi. Matplotlib tersedia melalui dependensi VoxCPM pada `requirements-gpu.txt`.

Input run: `metrics.jsonl`, `run.json`, `summary-final.json`, `test.jsonl`, dan `peak-vram.json`. Input evaluasi: `heldout-test-loss.json`. Ringkasan run harus memuat pemilihan checkpoint dan `paired_diagnostics` dari evaluasi yang selesai. Format saat ini menggunakan lima kondisi referensi, lima prompt, dua gaya, dan dua bahasa (100 pasangan baseline/adapter); sesuaikan skrip jika rancangan benchmark berubah.

Output berupa `index.html` yang dapat dibuka offline, tujuh grafik PNG/SVG, PDF tujuh halaman, CSV titik pengamatan, serta `report-data.json` berisi ringkasan, hash sumber, dan versi perangkat lunak. Grafik VRAM menunjukkan peak kumulatif allocator PyTorch. Error bar test menunjukkan rentang tiga seed noise pada setiap klip, bukan confidence interval atau tambahan sampel independen. ASR Jepang yang diperiksa ulang tetap diberi keterangan pada laporan.

## Analisis log umum

Untuk run instrumented lain, hilangkan `--evaluation-dir` agar grafik memakai `metrics.jsonl` saja. Output PNG/SVG/PDF memisahkan diffusion, stop, dan total loss, dengan update optimizer pada sumbu horizontal. Mean micro-batch digunakan bila tercatat; data yang tidak dicatat tidak diinterpolasi menjadi pengamatan baru. Contoh:

```powershell
.venv\Scripts\python.exe scripts/plot_training_report.py --run-dir experiments/voxcpm2/lora-maximum-20261212 --output-dir experiments/maximum-loss-analysis
```

Notebook `notebooks/dataset_audit.ipynb` dan `notebooks/training_analysis.ipynb` membaca artefak yang tersedia tanpa menjalankan training atau inferensi.
