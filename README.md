# Yuuka VoxCPM2

Proyek eksperimen TTS Jepang dan Indonesia berbasis VoxCPM2 untuk Yuuka Mathwife. Repositori ini berisi skrip persiapan dataset, transkripsi ASMR di CPU, inferensi, benchmark, serta konfigurasi LoRA dan full fine-tuning.

## Sumber dataset

- Suara dan transkrip dalam game. [Blue Archive Voice Data di ModelScope](https://www.modelscope.cn/datasets/Kara251/blue-archive-voice-data/tree/master/transcripts)
- ASMR A, sumber utama `Yuuka_ASMR.m4a`. [Bilibili BV1JU411F78r](https://www.bilibili.com/video/BV1JU411F78r/)
- ASMR B, sumber pembanding `Yuuka_ASMR_BV18_p1.m4a`. [Bilibili BV18G411p78j](https://www.bilibili.com/en/video/BV18G411p78j/)

Simpan audio dan transkrip di `data/`, bobot model di `models/`, serta checkpoint dan hasil run di `experiments/`. Panduan deployment menjelaskan struktur folder yang dibaca skrip.

## Lingkungan Python di PC tujuan

Setelah clone, buat ulang `.venv` dari Python 3.11 di PC tujuan. Virtual environment memakai path Python dan paket biner dari mesin yang membuatnya. [Dokumentasi Python venv](https://docs.python.org/3.11/library/venv.html)

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux**

```sh
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

Requirements CPU mencakup audit dataset dan transkripsi ASMR. Pindahkan `data/` utuh untuk melanjutkan pekerjaan dari hasil yang sudah ada. Transkripsi offline baru juga membutuhkan model faster-whisper lokal atau cache yang tersedia. [Panduan migrasi PC](docs/deploy-kampus.md#memindahkan-workspace-ke-pc-kampus)

Untuk inferensi dan training VoxCPM2, jalankan preflight di PC kampus, pilih build PyTorch sesuai perangkat, lalu gunakan `requirements-campus.txt` dalam virtual environment GPU terpisah.

- [Panduan dataset dan deployment](docs/deploy-kampus.md)
- [Spesifikasi proyek](PRD.md)
- [Benchmark Jepang dan Indonesia](configs/voxcpm2/benchmark.jsonl)
- [Perbandingan sumber ASMR](experiments/audio_source_comparison/comparison_report.md)
