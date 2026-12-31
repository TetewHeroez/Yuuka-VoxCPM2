# Repository architecture

The codebase organizes dataset preparation, training, inference, evaluation, and reporting around VoxCPM2 as its single TTS architecture.

```text
Yuuka-VoxCPM2/
  yuuka/
    data/          sources, decoding, game/ASMR preparation, transcription, alignment, recovery
    training/      explicit launcher, instrumented worker, stopping policy
    evaluation/    matched generation, ASR diagnostics, listening pages, local serving
    inference.py   batch inference and the cached interactive inference session
    prosody.py     style/pace/intonation presets and offline JP/ID auto-prosody
    models.py      experiment inventory and portable inference registry builder
    studio.py      Gradio interface
    runtime.py     paths, pinned versions, environment checks
    hardware.py    hardware preflight
    runs.py        immutable artifact readers and receipts
    reporting.py   saved-log plots and reports
  scripts/         thin executable entry points; legacy commands remain usable
  configs/         flat source, benchmark, model registry, and training configurations
  notebooks/       Colab Studio launcher and read-only analysis notebooks
  tests/           CPU compatibility, preservation, and switching checks
  docs/            deployment, architecture, and Studio guides
  data/            local audio and annotation history (ignored by Git)
  models/          shared pretrained VoxCPM2 plus auxiliary ASR/CLAP weights (ignored by Git)
  external/        pinned upstream source and third-party tools (ignored by Git)
  experiments/     new runs, reports, and Studio outputs (ignored by Git)
    voxcpm2/       historical runs kept at their original paths for provenance
```

Each subpackage groups cooperating operations for one workflow. Smaller shared utilities stay as single modules under `yuuka/`.

The [Colab launcher](../notebooks/colab_studio.ipynb) updates the checkout, installs the pinned upstream source and downloads the foundation to the VM. It calls `yuuka.models` to index Drive assets, then runs the same `scripts/studio.py` entry point as the desktop. The generated registry lives outside the checkout. See [Google Colab and Drive](studio.md#google-colab-and-drive).

## Legacy CLI and path compatibility

The Python files under `scripts/` are thin compatibility entry points. Importing them returns the corresponding `yuuka` implementation module, including public helper functions.

| Script entry point | Implementation |
|---|---|
| `scripts/prepare_game_dataset.py` | `yuuka/data/game.py`, shared `yuuka/data/audio.py` |
| `scripts/prepare_asmr_dataset.py` | `yuuka/data/asmr.py` |
| `scripts/asmr_source.py` | `yuuka/data/sources.py` |
| `scripts/detect_asmr_speech.py`, `scripts/transcribe_asmr.py` | `yuuka/data/transcription.py` |
| `scripts/align_asmr_sources.py` | `yuuka/data/alignment.py` |
| `scripts/measure_asmr_comparison.py` | `yuuka/evaluation/sources.py` |
| `scripts/prepare_blind_asmr_ab.py` | `yuuka/evaluation/listening.py`, `yuuka/evaluation/listening.html` |
| `scripts/train_voxcpm2.py` | `yuuka/training/launch.py` |
| `scripts/generate_voxcpm2.py` | `yuuka/inference.py` |
| `scripts/voxcpm2_runtime.py` | `yuuka/runtime.py` |
| `scripts/hardware_preflight.py` | `yuuka/hardware.py` |
| `scripts/plot_training_report.py` | `yuuka/reporting.py` |

Configuration files sit flat under `configs/`. The Python CLI still resolves the three legacy paths `configs/voxcpm2/{lora.json,full.json,benchmark.jsonl}` to `configs/{lora.json,full.json,benchmark.jsonl}`. Any explicitly supplied existing file takes precedence.

Historical experiment outputs stay under `experiments/voxcpm2/` so stored paths, linked audio, and checkpoint provenance remain intact. New runs and reports write directly under `experiments/<name>/`. `models/VoxCPM2/` separates synthesis weights from auxiliary Whisper and CLAP weights, and `external/VoxCPM/` holds the pinned upstream checkout.

## Compatibility and reproducibility

- Run commands from the repository root, or invoke `scripts/start_studio.ps1` from any directory.
- Direct scripts work without installing this repository as a package. Optional editable installation uses `python -m pip install -e .` (requires `setuptools` and `wheel`).
- PyAV and `faster-whisper` are imported lazily so CPU transcription dependencies are not required to launch Studio.
- `configs/lora-maximum.yaml` records the completed Maximum run recipe. Training requires an explicit `--execute` flag and a fresh run directory.
- Dataset recovery helpers in `yuuka/data/curation.py` accept explicit input and output paths and do not run at import time.
- The two analysis notebooks read saved artifacts only. The Colab launcher can save generated audio to Drive. Report generators require a new output directory and refuse to overwrite existing reports.

Run the CPU test suite with `python -m unittest discover -s tests -v`. GPU verification generates new WAVs explicitly through `InferenceSession`.
