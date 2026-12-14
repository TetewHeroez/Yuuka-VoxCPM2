# Repository architecture

VoxCPM2 is the project architecture. Dataset preparation, inference, training,
and evaluation are workflows around that architecture, not interchangeable backends.

```text
Yuuka-VoxCPM2/
  yuuka/
    data/          sources, decoding, game/ASMR preparation, transcription, alignment, recovery
    training/      explicit launcher, instrumented worker, stopping policy
    evaluation/    matched generation, ASR diagnostics, listening pages, local serving
    inference.py   batch inference and the cached interactive inference session
    models.py      read-only inventory and registry lookup
    studio.py      Gradio interface
    runtime.py     paths, pinned versions, environment checks
    hardware.py    hardware preflight
    runs.py        immutable artifact readers and receipts
    reporting.py   saved-log plots and reports
  scripts/         thin executable entry points; old commands remain usable
  configs/         flat source, benchmark, model registry, and training configurations
  notebooks/       read-only dataset and training-log exploration
  tests/           CPU compatibility, preservation, and switching checks
  docs/            deployment, architecture, and inference instructions
  data/            original/prepared audio and annotation history (local, preserved)
  models/          shared pretrained VoxCPM2 plus distinct ASR/CLAP weights (local, preserved)
  external/        pinned upstream code and third-party tools (local, preserved)
  experiments/     new runs/reports/Studio outputs
    voxcpm2/       historical runs with original paths, metadata, and checkpoints
```

Each package groups a workflow with multiple cooperating operations. Small shared
responsibilities stay in single modules. There is no model-backend hierarchy,
service layer, or second foundation copy per adapter.

## Migration from the previous layout

Previously, `scripts/` held dataset, training, hardware, inference, visualization,
and HTML implementations together. Reusable maximum-dataset recovery, fixed-seed
validation, and stopping logic lived in dated experiment scripts. Configuration
was split between `configs/asmr.json` and `configs/voxcpm2/`. Plot documentation
was repeated, and the README described only the first main run.

| Previous implementation | Current implementation |
|---|---|
| `scripts/prepare_game_dataset.py` | `yuuka/data/game.py`, shared `audio.py` |
| `scripts/prepare_asmr_dataset.py` | `yuuka/data/asmr.py` |
| `scripts/asmr_source.py` | `yuuka/data/sources.py` |
| `scripts/detect_asmr_speech.py`, `transcribe_asmr.py` | `yuuka/data/transcription.py` |
| `scripts/align_asmr_sources.py` | `yuuka/data/alignment.py` |
| `scripts/measure_asmr_comparison.py` | `yuuka/evaluation/sources.py` |
| `scripts/prepare_blind_asmr_ab.py` and its HTML | `yuuka/evaluation/listening.py`, `listening.html` |
| `scripts/train_voxcpm2.py` | `yuuka/training/launch.py` |
| `scripts/generate_voxcpm2.py` | `yuuka/inference.py` |
| `scripts/voxcpm2_runtime.py` | `yuuka/runtime.py` |
| `scripts/hardware_preflight.py` | `yuuka/hardware.py` |
| `scripts/plot_training_report.py` | `yuuka/reporting.py` |
| `configs/voxcpm2/{lora.json,full.json,benchmark.jsonl}` | `configs/{lora.json,full.json,benchmark.jsonl}` |
| Dated maximum recovery/worker/stop/ASR implementations | Reusable functions in `data/curation.py`, `training/`, `evaluation/asr.py`; originals preserved |

The old Python script names are compatibility entry points. Imports through those
names return the implementation module, including public helper functions.
The three known old config paths resolve to their new locations through the
Python CLI; arbitrary external tools opening the old physical paths must update
them. An existing explicitly supplied file always takes precedence.

Only `configs/voxcpm2/` was consolidated. Renaming `experiments/voxcpm2/` would
break stored absolute paths, linked audio, and checkpoint provenance, so its
history stays in place. New outputs use `experiments/<name>/` directly.
`models/VoxCPM2/` distinguishes synthesis weights from auxiliary Whisper and CLAP
weights. `external/VoxCPM/` is upstream source, not another copy of model weights.

## Compatibility and reproducibility

- Run commands from the repository root, or use `scripts/start_studio.ps1` from any directory.
- Direct scripts work without installing this repository as a package. Optional
  editable installation uses `python -m pip install -e .`; it requires setuptools
  and wheel. The existing GPU environment does not need rebuilding for Studio.
- Install CPU transcription dependencies only when using those workflows.
  PyAV and faster-whisper are lazy imports; their absence does not block Studio.
- `configs/lora-maximum.yaml` records the completed experiment's recipe. It is
  not an instruction to train. Training still requires an explicit execution flag
  and a new run directory; this maintenance task ran no training.
- Recovery functions accept explicit input/output paths and consume the saved
  audit schemas. They do not run at import. Historical scripts remain archival
  evidence; do not import scripts with top-level experiment execution.
- Notebooks read existing artifacts. Generated reports require a new output
  directory and never replace an old report.

Run CPU checks with `python -m unittest discover -s tests -v`. GPU verification
is separate and explicitly generates new WAVs using the inference session.
