# Yuuka VoxCPM2

Proyek eksperimen TTS Jepang dan Indonesia berbasis VoxCPM2 untuk Yuuka Mathwife. Repositori ini berisi skrip persiapan dataset, transkripsi ASMR di CPU, inferensi, benchmark, serta konfigurasi LoRA dan full fine-tuning.

## Sumber dataset

- Suara dan transkrip dalam game. [Blue Archive Voice Data di ModelScope](https://www.modelscope.cn/datasets/Kara251/blue-archive-voice-data/tree/master/transcripts)
- ASMR A, sumber utama `Yuuka_ASMR.m4a`. [Bilibili BV1JU411F78r](https://www.bilibili.com/video/BV1JU411F78r/)
- ASMR B, sumber pembanding `Yuuka_ASMR_BV18_p1.m4a`. [Bilibili BV18G411p78j](https://www.bilibili.com/en/video/BV18G411p78j/)

Simpan audio dan transkrip di `data/`, bobot model di `models/`, serta checkpoint dan hasil run di `experiments/`. Panduan deployment menjelaskan struktur folder yang dibaca skrip.

## Setup Python

Setelah clone, buat `.venv` dengan Python 3.11. Virtual environment memakai path Python dan paket biner dari mesin yang membuatnya. [Dokumentasi Python venv](https://docs.python.org/3.11/library/venv.html)

Gunakan `requirements.txt` untuk preprocessing dan transkripsi CPU.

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

Pindahkan `data/` utuh untuk melanjutkan pekerjaan di komputer lain. Transkripsi offline baru juga membutuhkan model faster-whisper lokal atau cache yang tersedia. [Panduan migrasi](docs/deployment.md#memindahkan-workspace)

Untuk inferensi dan training VoxCPM2, jalankan preflight GPU, pasang build PyTorch sesuai perangkat, lalu gunakan `requirements-gpu.txt` di `.venv`.

- [Panduan dataset dan deployment](docs/deployment.md)
- [Spesifikasi proyek](PRD.md)
- [Benchmark Jepang dan Indonesia](configs/voxcpm2/benchmark.jsonl)
- [Perbandingan sumber ASMR](experiments/audio_source_comparison/comparison_report.md)
