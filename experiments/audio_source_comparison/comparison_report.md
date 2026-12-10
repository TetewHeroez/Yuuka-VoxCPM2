# Perbandingan sumber ASMR Yuuka

**Eksperimen ditutup. Sumber utama ASMR adalah `data/raw/asmr/Yuuka_ASMR.m4a`.**

Eksperimen ini membandingkan lima potongan dialog yang sama pada `Yuuka_ASMR.m4a` (lama) dan `Yuuka_ASMR_BV18_p1.m4a` (baru). Keduanya AAC stereo. Sumber lama berdurasi **1:53:17,910** dengan bitrate stream 200,0 kbps pada 44,1 kHz. Sumber baru berdurasi **1:15:24,608** dengan bitrate stream 189,4 kbps pada 48 kHz. Kesimpulan hanya berlaku untuk ucapan yang disampel dari bagian yang tersedia di kedua sumber.

Rujukan rekaman mengikuti label pada lampiran pengguna. Sumber A adalah `Yuuka_ASMR.m4a` dan sumber B adalah `Yuuka_ASMR_BV18_p1.m4a`. Label playback blind tetap mengikuti kunci per pasangan di bagian keputusan. [Sumber A](https://www.bilibili.com/video/BV1JU411F78r/) · [Sumber B](https://www.bilibili.com/en/video/BV18G411p78j/)

## Verifikasi dialog dan timestamp

Kandidat berasal dari segmen ucapan Jepang pada hasil transkripsi master. Alignment mencari korelasi waveform mono 16 kHz di sekitar waktu tiap klip, lalu memeriksa posisi awal, tengah, dan akhir. Korelasi keseluruhan berkisar **0,9312–0,9956**. Korelasi terendah dari 15 titik pemeriksaan adalah **0,9133**, dan ketiga titik setiap pasangan menyepakati lag pada resolusi 0,0625 ms. Offset baru relatif terhadap lama berubah dari **−2,06 ms** hingga **−59,19 ms** pada pasangan yang dipilih.

| Pasangan | Lama mulai–akhir (detik) | Baru mulai–akhir (detik) | Durasi (detik) | Kemiripan ASR |
| --- | ---: | ---: | ---: | ---: |
| p01 | 352,610–356,910 | 352,608–356,908 | 4,30 | 100% |
| p02 | 1232,140–1238,440 | 1232,136–1238,436 | 6,30 | 92,3% |
| p03 | 2241,720–2248,900 | 2241,699–2248,879 | 7,18 | 100% |
| p04 | 3193,170–3197,770 | 3193,137–3197,737 | 4,60 | 100% |
| p05 | 3772,250–3778,200 | 3772,191–3778,141 | 5,95 | 86,4% |

VAD mendeteksi ucapan pada kedua versi di setiap pasangan. ASR Jepang offline menghasilkan teks ternormalisasi identik pada p01, p03, dan p04. ASR membaca beberapa karakter secara berbeda pada p02 dan p05. Keselarasan waktu dan korelasi waveform lokal yang konsisten pada kedua pasangan itu mendukung kecocokan rekaman dialog. Bukti ASR disimpan lokal di `dialogue_verification.json`.

## Ekstraksi dan loudness matching

Kelima pasangan diekstrak menjadi sepuluh WAV stereo PCM 24-bit pada 48 kHz. Kedua versi dalam setiap pasangan memiliki jumlah frame yang sama. Integrated loudness diukur dengan filter `ebur128` FFmpeg. Target tiap pasangan mengikuti versi yang lebih pelan dengan headroom true peak, menggunakan atenuasi konstan pada salinan. Pengukuran ulang WAV menghasilkan selisih **di bawah 0,01 LU** pada semua pasangan. [FFmpeg ebur128](https://ffmpeg.org/ffmpeg-filters.html#ebur128) · [ITU-R BS.1770](https://www.itu.int/rec/R-REC-BS.1770/en)

## Hasil pengukuran

RMS latar diukur pada 10% blok 100 ms paling tenang yang sama di kedua versi. Bagian ini dapat memuat ambiens atau ucapan yang sangat pelan. Nilai negatif berarti versi baru lebih pelan pada blok tersebut setelah loudness matching.

| Pasangan | Δ RMS latar baru − lama, stereo 48 kHz | Δ RMS latar baru − lama, mono 16 kHz |
| --- | ---: | ---: |
| p01 | −3,58 dB | −0,78 dB |
| p02 | −3,81 dB | −1,41 dB |
| p03 | −8,34 dB | +0,17 dB |
| p04 | −1,04 dB | −0,44 dB |
| p05 | −16,71 dB | −3,17 dB |
| **Median** | **−3,81 dB** | **−0,78 dB** |

- **Latar.** Versi baru lebih pelan pada kelima pasangan di stereo 48 kHz. Keunggulannya mengecil setelah konversi ke mono 16 kHz, yaitu format masukan VoxCPM2. Pada p03, versi lama sedikit lebih pelan pada pengukuran mono 16 kHz. [Panduan fine-tuning VoxCPM](https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html)
- **Spektrum dan kompresi.** Energi aktif versi baru lebih rendah sekitar 10–16 dB pada 16–20 kHz dan 46–63 dB pada 20–22,05 kHz. Level kedua versi pada dua band 8–12 dan 12–16 kHz berbeda paling banyak 0,21 dB. Roll-off 95% berada di sekitar 797–1172 Hz, dengan selisih antarsumber hingga 23,44 Hz. Perubahan ini menunjukkan berkurangnya energi frekuensi tinggi pada versi baru. Penyebabnya belum bisa diatribusikan ke encoder AAC, pemrosesan sebelumnya, atau master yang berbeda. Artefak seperti desis metalik atau transien yang terdengar kabur dinilai lewat A/B.
- **Clipping.** Pada lima pasangan, seluruh sampel native hasil dekode berada di bawah full scale. Estimasi true peak berada pada **−7,92 sampai −3,94 dBTP** sebelum pencocokan loudness. Pemeriksaan ini terbatas pada klip uji dan tidak mendeteksi clipping yang mungkin sudah tercetak pada master sebelum pengodean.
- **Kejernihan vokal.** Korelasi waveform mono 16 kHz tinggi. Perbedaan ASR pada dua pasangan tidak cukup untuk membedakan kejernihan antarsumber. Pengukuran latar memberi konteks untuk preferensi saat mendengar.

## Blind A/B dan keputusan

Pengguna menyampaikan pilihan **A** sebagai keputusan akhir. Label A/B diacak per pasangan. Kunci `listening_bundle/blind_key.local.json` memetakan A ke `Yuuka_ASMR.m4a` untuk p01, p02, dan p03, serta ke `Yuuka_ASMR_BV18_p1.m4a` untuk p04 dan p05.

Pilihan A diterapkan ke kelima pasangan dan dihitung sebagai preferensi keseluruhan **3–2** untuk `Yuuka_ASMR.m4a`. Keputusan ini memakai pilihan keseluruhan yang disampaikan pengguna. Skor kategori tidak tersedia. Transkripsi, segmentasi, dan persiapan dataset VoxCPM2 memprioritaskan sumber tersebut. [Konfigurasi ASMR](../../configs/asmr.json)

## Catatan reproduksi

Perintah berikut mendokumentasikan proses eksperimen dari root proyek dengan environment CPU dari `requirements.txt`. Inputnya adalah dua M4A di `data/raw/asmr/`, `data/transcripts/asmr/master_vad_asr/review.csv`, dan cache lokal model Whisper `medium`.

```sh
python scripts/align_asmr_sources.py --verify-dialogue
python scripts/measure_asmr_comparison.py
python scripts/prepare_blind_asmr_ab.py
```

Untuk hasil dalam format JSON, perintah `python scripts/prepare_blind_asmr_ab.py --ratings path/to/listening_ratings.json` menerjemahkan pilihan anonim dan menghitung jumlah preferensi tiap sumber. Satu direktori listening bundle menyimpan satu pengacakan.

Artefak lokal meliputi `alignment.json`, `dialogue_verification.json`, `metrics.json`, `matched/`, dan `listening_bundle/`. SHA-256 kedua sumber cocok sebelum dan setelah eksperimen. Semua klip uji berada di direktori eksperimen, terpisah dari audio dan manifest training.
