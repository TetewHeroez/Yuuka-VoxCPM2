# Yuuka VoxCPM2

Proyek eksperimen TTS Jepang dan Indonesia berbasis VoxCPM2 untuk Yuuka Mathwife. Repositori ini berisi skrip persiapan dataset, transkripsi ASMR di CPU, inferensi, benchmark, serta konfigurasi LoRA dan full fine-tuning.

## Sumber dataset

- Suara dan transkrip dalam game. [Blue Archive Voice Data di ModelScope](https://www.modelscope.cn/datasets/Kara251/blue-archive-voice-data/tree/master/transcripts)
- Rekaman ASMR. [Hayase Yuuka ASMR di Bilibili](https://www.bilibili.com/en/video/BV18G411p78j/)

Simpan audio dan transkrip di `data/`, bobot model di `models/`, serta checkpoint dan hasil run di `experiments/`. Panduan deployment menjelaskan struktur folder yang dibaca skrip.

## Menjalankan workflow

Gunakan Python 3.11. Audit dataset dan transkripsi ASMR dapat dijalankan di CPU. Jalankan preflight di PC kampus sebelum menyiapkan lingkungan GPU untuk inferensi dan training.

```sh
python scripts/hardware_preflight.py
```

- [Panduan dataset dan deployment](docs/deploy-kampus.md)
- [Spesifikasi proyek](PRD.md)
- [Benchmark Jepang dan Indonesia](configs/voxcpm2/benchmark.jsonl)
