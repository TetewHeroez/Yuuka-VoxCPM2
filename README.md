# Yuuka VoxCPM2

An experimental Japanese and Indonesian TTS project built on VoxCPM2 for Hayase Yuuka's voice, intended as the voice engine for Yuuka Mathwife. It covers dataset preparation, reference-based zero-shot cloning, LoRA fine-tuning, evaluation, and a local Gradio studio.

## What it does

- Prepares game and ASMR recordings, transcripts, segments, and training manifests.
- Generates speech from local reference audio using VoxCPM2 controllable cloning.
- Compares models across identical Japanese and Indonesian prompts, references, settings, and seeds.
- Plots loss components, learning rate, gradient norms, VRAM, and held-out test metrics from saved logs.
- Serves Yuuka TTS Studio, a local Gradio interface for switching between preserved adapters on one foundation model.

## Yuuka TTS Studio

For a Colab T4, open the [Studio notebook](notebooks/colab_studio.ipynb) and follow the [Google Drive setup](docs/studio.md#google-colab-and-drive). The notebook downloads VoxCPM2 to the runtime and reads optional adapters and WAVs from Drive.

After setting up Python 3.11, downloading the VoxCPM2 weights, and adding local reference audio (see [docs/deployment.md](docs/deployment.md)), run from the repository root:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\studio.py
```

Alternatively, run `& '.\scripts\start_studio.ps1'` in PowerShell, or `python scripts/studio.py` on Linux/macOS.

Open `http://127.0.0.1:7860`, enter Japanese or Indonesian text, choose a model, generation mode (Controllable Cloning, Ultimate Cloning, or Voice Design), built-in or uploaded reference, and style/pace/intonation controls (18 presets plus `Auto from text`), then generate. The default settings are Controllable Cloning, `neutral` style (blank control prompt), CFG `2`, `10` diffusion steps, seed `42`, and max length `512` frames, with denoising and text normalization turned off.

The Studio keeps one VoxCPM2 foundation loaded in GPU memory and swaps compatible LoRA adapters in place. Outputs and metadata JSON files are written to `experiments/studio/`. See [docs/studio.md](docs/studio.md) for registry configuration and local operation.

## Experiment summary

The local LoRA experiments used the `openbmb/VoxCPM2` foundation with rank/alpha `32`:

| Model | Training data | Completed optimizer updates |
|---|---|---:|
| Foundation VoxCPM2 | Original pretrained model | - |
| Main LoRA | 41 clips | `100` |
| Expanded LoRA | 542 auto-approved clips | `300` |
| Maximum LoRA | 837 audio-text pairs from 831 source clips | `950` (early stop; update `900` selected by val diffusion loss) |

`LoRA Maximum` update `950` (`maximum-950`) is configured as the Studio default after listening evaluation, falling back to Foundation when local adapter files are absent. Foundation, LoRA 100, LoRA 300, and Maximum updates `300` (lowest validation total and stop loss) and `900` (lowest validation diffusion loss) remain selectable. Lower validation loss and passing ASR checks do not establish better voice similarity or naturalness without listening evaluation.

Raw audio, datasets, model weights, and training checkpoints are excluded from Git. `configs/models.json` stores the registry schema and relative paths from local runs; a fresh clone needs `models/VoxCPM2/` plus any local reference WAVs or LoRA checkpoints you register.

## Repository layout

| Path | Purpose |
|---|---|
| [`yuuka/`](yuuka/) | Dataset, training, inference, evaluation, and reporting modules |
| [`scripts/`](scripts/) | CLI entry points, including compatible legacy script names |
| [`configs/`](configs/) | Source selection, benchmark prompts, training recipes, and model registry |
| [`notebooks/`](notebooks/) | Colab Studio launcher and read-only analysis of datasets and training logs |
| [`tests/`](tests/) | Compatibility, preservation, and adapter-switching tests |
| [`docs/deployment.md`](docs/deployment.md) | Environment setup, dataset workflow, inference, and training guide |
| [`docs/architecture.md`](docs/architecture.md) | Directory layout and legacy CLI compatibility |
| [`docs/studio.md`](docs/studio.md) | Gradio UI, model registry, and local operation |
| `data/`, `models/`, `external/`, `experiments/` | Local audio, weights, pinned dependencies, and run outputs (ignored by Git) |

## Setup

Use Python 3.11 and a local `.venv`. CPU preparation dependencies live in `requirements.txt`; GPU inference and training dependencies live in `requirements-gpu.txt`. Follow [docs/deployment.md](docs/deployment.md) for full installation steps.

Scripts run directly without installing the package. For editable development or the pinned Gradio UI extra:

```powershell
python -m pip install -e .
python -m pip install -e ".[studio]"
```

Run the CPU test suite with:

```powershell
python -m unittest discover -s tests -v
```

Plot logs from a completed run without running training or inference:

```powershell
.\.venv\Scripts\python.exe scripts\plot_training_report.py `
  --run-dir experiments/voxcpm2/lora-maximum-20261212 `
  --output-dir experiments/maximum-loss-analysis
```

Pick a new `--output-dir` for each report. Pass `--evaluation-dir` to include paired before/after metrics.

## License and disclaimer

Source code in this repository is licensed under the Apache License 2.0 ([LICENSE](LICENSE)), matching upstream [OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM).

This is an independent fan research project centered on Hayase Yuuka from Blue Archive, with no affiliation with Nexon Games or Yostar. No third-party voice recordings, character assets, or model weights are distributed here. Supply your own permitted audio and download `openbmb/VoxCPM2` directly from Hugging Face.
