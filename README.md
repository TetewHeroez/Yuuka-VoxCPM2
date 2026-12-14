# Yuuka VoxCPM2

An experimental Japanese–Indonesian speech project built around **VoxCPM2**, exploring a consistent Hayase Yuuka voice for mathematical explanations, questions, and natural conversation.

The long-term goal is to provide the voice engine for **Yuuka Mathwife**. This repository brings together reference-based voice cloning, dataset preparation, LoRA adaptation, and reproducible listening comparisons. VoxCPM2 is its central model architecture.

## What it does

- Prepares game and ASMR recordings, transcripts, segments, and auditable training manifests.
- Generates speech using existing Yuuka reference audio.
- Compares models using identical Japanese and Indonesian prompts, references, settings, and seeds.
- Tracks loss components, checkpoints, VRAM, and held-out evaluation results.
- Provides **Yuuka TTS Studio**, a local interface for selecting preserved models and generating downloadable WAVs.

## Use Yuuka TTS Studio

On the configured Windows PC, run from the repository root:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\studio.py
```

Open **http://127.0.0.1:7860**. Enter Japanese or Indonesian text, choose a model and checkpoint, select a Yuuka reference, and generate. Start with CFG **2**, **10** diffusion steps, and seed **42**. Denoising and normalization are disabled.

The Studio keeps one foundation in memory and switches compatible LoRA adapters. WAVs and generation metadata are saved under `experiments/studio/`, separately from training artifacts. See the [Studio guide](docs/studio.md) for model selection, preservation, and local operation.

## Current status

The adaptation experiments are complete. Preserved models include:

| Model | Training data | Completed optimizer updates |
|---|---|---:|
| Foundation VoxCPM2 | Original pretrained model | — |
| Main LoRA | 41 clips | 100 |
| Expanded LoRA | 542 auto-approved clips | 300 |
| Maximum LoRA | 837 audio–text pairs from 831 source clips | 950, stopped early |

The Maximum run retains checkpoints throughout training, including updates **300**, **900**, and **950**. Update 900 was selected by validation diffusion loss. Foundation remains the Studio default; numerical improvements and successful inference do not establish better voice similarity or naturalness.

No additional training is scheduled. Existing checkpoints, datasets, logs, and listening comparisons remain in their original locations. The model registry references the original weights and records duplicate checkpoint aliases without copying or merging adapters.

## Repository guide

| Path | Purpose |
|---|---|
| [`yuuka/`](yuuka/) | Reusable dataset, training, inference, evaluation, and reporting code |
| [`scripts/`](scripts/) | Lightweight entry points, including compatible historical CLI names |
| [`configs/`](configs/) | Source selection, benchmark prompts, training recipes, and model registry |
| [`notebooks/`](notebooks/) | Read-only dataset and training-log analysis |
| [`tests/`](tests/) | Compatibility, preservation, and adapter-switching checks |
| [`docs/deployment.md`](docs/deployment.md) | Environment and dataset workflow guide |
| [`docs/architecture.md`](docs/architecture.md) | Directory responsibilities and migration mapping |
| [`PRD.md`](PRD.md) | Product goals and longer-term direction |
| `data/`, `models/`, `external/`, `experiments/` | Local data, weights, pinned dependencies, and experiment history; generally excluded from Git |

Historical `experiments/voxcpm2/` paths are preserved for reproducibility. New outputs use `experiments/<name>/` directly. Configuration files are flat under `configs/`.

## Setup Python

Use **Python 3.11** and a local `.venv`. CPU preparation dependencies are in `requirements.txt`; GPU dependencies are in `requirements-gpu.txt`. Follow the [deployment guide](docs/deployment.md) when setting up a new PC. The configured PC already has the working environment and checkpoints; launching Studio does not reinstall or download them.

Direct script commands work without a package installation. For development, optional editable installation is `python -m pip install -e .`; the `studio` extra pins the tested Gradio version. Tests run with `python -m unittest discover -s tests -v`.

Saved logs can be plotted without training or inference:

```powershell
.\.venv\Scripts\python.exe scripts\plot_training_report.py `
  --run-dir experiments/voxcpm2/lora-maximum-20261212 `
  --output-dir experiments/maximum-loss-analysis
```

Choose a new output directory for each report. The existing main-run paired report remains available through the same command with `--evaluation-dir`.

## Where it is heading

Future work focuses on a practical inference interface, repeatable listening evaluation, expressive delivery for explanations, and integration into Yuuka Mathwife. Further adaptation would require a separate experiment decision informed by listening results.

A potential open-source release would share reusable code, configurations, analysis methods, and examples that others can use with their own permitted audio. A project license and contribution guidelines still need to be established. Repository access does not grant redistribution rights to third-party recordings, character assets, or model weights.

This is an independent fan research project centered on Hayase Yuuka from Blue Archive, with no official affiliation.
