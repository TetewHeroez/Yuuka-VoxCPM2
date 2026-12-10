# Referensi pembanding VITS A0 dan A1

| Referensi | WAV | Checkpoint dan konfigurasi | Status |
| --- | --- | --- | --- |
| VITS A0 | Belum ditemukan | Belum ditemukan | Pending |
| VITS A1 | Belum ditemukan | Belum ditemukan | Pending |

Pencarian lokal pada 10 Desember 2026 belum menemukan aset A0/A1. Lokasi historis hasil eksperimen di proyek Yuuka Mathwife adalah `voice-test/results/05_vits_checkpoints/`.

Benchmark utama memakai referensi rekaman Yuuka asli. Ketika proyek lama ditemukan, periksa label tiap run, konfigurasi, checkpoint generator, dan metadata atau log WAV untuk memastikan asal A0 dan A1. Simpan WAV yang terverifikasi sebagai dua profil pembanding terpisah dan catat path relatifnya, checkpoint asal, serta teks sumber jika tersedia. Gunakan referensi asli, A0, dan A1 dalam run terpisah dengan teks JP dan ID, seed, serta parameter VoxCPM2 yang sama.

Jika yang tersedia hanya checkpoint, identifikasi runtime VITS dan revisi kode dari konfigurasi atau catatan eksperimen. Gunakan runtime tersebut dengan konfigurasi asli dan checkpoint generator yang sesuai untuk menghasilkan satu WAV berlabel per run. Catat perintah, teks, dan konfigurasi inferensi bersama hasilnya. Simpan hasil di workspace ini dan perlakukan proyek lama sebagai sumber baca-saja.
