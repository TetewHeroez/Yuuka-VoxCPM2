# Dataset and deployment guide

This guide covers environment setup, local dataset preparation, GPU preflight, zero-shot inference, LoRA or full fine-tuning, evaluation, and training reports. For interactive inference once setup is complete, see [studio.md](studio.md). For directory responsibilities and legacy CLI mappings, see [architecture.md](architecture.md).

Run commands from the repository root with Python 3.11. Paths are consistent across Windows and Linux. Preprocessing, transcription, and manifest validation run on CPU; inference, zero-shot benchmarks, and training require a CUDA GPU (ROCm requires verifying PyTorch and TorchCodec compatibility separately).

## 1. Local input data

Raw audio, transcripts, model weights, and experiment outputs are excluded from Git. Supply your own permitted recordings and place them under `data/`:

- Short/game clips: audio files under `data/raw/game/Hayase_Yuuka_JP/audios/` with a transcript list at `data/raw/game/Hayase_Yuuka_JP.list`.
- Long-form/ASMR recordings: source audio and working master WAV under `data/raw/asmr/`, configured in [configs/asmr.json](../configs/asmr.json).

`configs/asmr.json` specifies paths relative to `--dataset-root` for `primary_asmr_source`, `working_master`, and `transcription_dir`. Update it if your local filenames differ.

## 2. Game and short-clip dataset workflow

Install CPU dependencies from `requirements.txt` (PyAV and NumPy) inside a Python 3.11 `.venv`, then audit the clips:

```sh
python scripts/prepare_game_dataset.py --dataset-root data audit
```

Outputs are written under `data/processed/game/`:

| Output | Contents |
| --- | --- |
| `audit.json` | Record counts, path checks, source sample rates, durations, and QC flags |
| `inventory.csv` | Clip ID, metadata, transcript, source SHA-256, duration, level, silence, and clipping stats |
| `wav/` | Mono PCM16 16 kHz copies for VoxCPM2 encoder input |
| `review.csv` | Reviewer decisions filled in after listening |

The audit flags frames below `-50` dBFS as quiet, trailing silence longer than `0.5` s, and samples near full scale. Check flagged clips by ear to separate noise, quiet phonemes, silence, and clipping. VoxCPM2 encodes at `16` kHz and decodes at `48` kHz; see the [VoxCPM fine-tuning documentation](https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html).

In `review.csv`, copy `clip_id` from `inventory.csv`, verify the transcript (use `corrected_text` for fixes), and set the decision to `eligible`, `reference`, `evaluation`, or `exclude`. Leave undecided rows out of `review.csv` until reviewed. Export manifests with:

```sh
python scripts/prepare_game_dataset.py --dataset-root data export --seed 42
```

This writes `train.jsonl`, `val.jsonl`, `test.jsonl`, and `references.json` to `data/processed/game/manifests/`. Each training row contains `audio`, `text`, and `duration`. Identical normalized transcripts are grouped into the same split, and duplicate source bytes among approved clips must be resolved before export. Keep the relative layout between `manifests/` and `wav/` intact when moving data.

## 3. Long-form audio transcription and segmentation (CPU)

CPU transcription uses `faster-whisper` (tested with `faster-whisper 1.2.1` and `medium` int8 on CPU). Pass `--model` to point at a local snapshot directory (for example `models/faster-whisper-medium`), or let `faster-whisper` use your local Hugging Face cache. `--input` overrides the working master WAV and `--output-dir` sets the draft folder relative to `--dataset-root`.

```sh
python scripts/transcribe_asmr.py --dataset-root data --output-dir transcripts/asmr/master_vad --vad-only
python scripts/transcribe_asmr.py --dataset-root data --output-dir transcripts/asmr/pilot_300_480 --start 300 --end 480 --window-seconds 60 --model medium --threads 6 --beam-size 1
python scripts/transcribe_asmr.py --dataset-root data --output-dir transcripts/asmr/master_vad_asr --vad-filter --threads 6
```

Without `--start` and `--end`, the entire working master is scanned. Rerunning the same command resumes from completed `window_*.json` files; use a new `--output-dir` for different settings. Each window JSON records segment and word timestamps in seconds from the start of the master, and `review.csv` summarizes the draft.

`--vad-filter` speeds up processing by skipping non-speech regions, which can miss soft whispers. Run a bounded range without `--vad-filter` (as in the pilot command above) when checking whispered passages. Check segment boundaries, transcripts, noise, and speaker consistency before using clips for training.

Segment candidate mono PCM16 16 kHz clips from the draft and export reviewed manifests:

```sh
python scripts/prepare_asmr_dataset.py --dataset-root data segment
python scripts/prepare_asmr_dataset.py --dataset-root data export
```

Fill `data/processed/asmr/review.csv` with `train`, `val`, `test`, or `exclude` (plus `corrected_text` where needed) before running `export`. Pass `--train-manifest` and `--val-manifest` to `scripts/train_voxcpm2.py` to train on exported ASMR manifests.

## 4. GPU preflight, upstream VoxCPM, and model weights

Collect a hardware inventory before installing GPU packages. Run from the target drive or pass `--disk-path`:

```sh
python scripts/hardware_preflight.py --output experiments/hardware-inventory.json
```

Create and activate a Python 3.11 `.venv` (`.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux). Install PyTorch and `torchaudio` matching your OS and GPU driver, plus a compatible TorchCodec build and shared FFmpeg libraries. See the [PyTorch install selector](https://pytorch.org/get-started/locally/) and [TorchCodec installation guide](https://github.com/meta-pytorch/torchcodec#installing-torchcodec).

Clone upstream VoxCPM v2.0.3 (expected commit `19b6bf7590025418821a86dcb817504e0ad7e5df`), install GPU requirements, and verify CUDA and `bfloat16`:

```sh
git clone --depth 1 --branch 2.0.3 https://github.com/OpenBMB/VoxCPM.git external/VoxCPM
git -C external/VoxCPM rev-parse HEAD
python -m pip install -r requirements-gpu.txt
python -m pip check
python -c "import torch, torchaudio, torchcodec, voxcpm, tensorboardX, yaml"
python scripts/hardware_preflight.py --probe-torch --output experiments/hardware.json
```

See the [pinned VoxCPM source](https://github.com/OpenBMB/VoxCPM/tree/19b6bf7590025418821a86dcb817504e0ad7e5df) and the [VoxCPM ROCm FAQ](https://voxcpm.readthedocs.io/en/latest/faq.html#wsl2-rocm-community-workaround) if using AMD GPUs.

Download the pinned `openbmb/VoxCPM2` checkpoint and record the resolved environment:

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/VoxCPM2', revision='7936080b41163874f38610f46f438e2c0757f9fd', local_dir='models/VoxCPM2')"
python -m pip freeze > experiments/requirements-resolved.txt
```

See the [VoxCPM2 model card](https://huggingface.co/openbmb/VoxCPM2) for model license and usage details.

## 5. Inference and zero-shot benchmark

Running without `--execute` validates inputs and prints the plan without loading the model. `configs/benchmark.jsonl` contains paired Japanese and Indonesian prompts covering math explanations, questions, and style tests.

```sh
python scripts/generate_voxcpm2.py --model-dir models/VoxCPM2 --model-version openbmb/VoxCPM2@7936080b41163874f38610f46f438e2c0757f9fd --batch configs/benchmark.jsonl --output experiments/baseline
```

Add `--execute` after GPU preflight to synthesize WAVs and sidecar JSON files (model version, reference, prompt, seed, and settings). For zero-shot voice cloning, write to a separate `--output` directory and pass `--reference-wav path/to/ref.wav --voice-profile profile_name`. Keep prompt IDs, styles, seeds, and generation parameters identical across runs when comparing models.

## 6. LoRA and full fine-tuning

Use reviewed train and validation manifests. Without `--execute`, the script prints the resolved plan without allocating GPU memory:

```sh
python scripts/train_voxcpm2.py --mode lora --model-dir models/VoxCPM2 --model-version openbmb/VoxCPM2@7936080b41163874f38610f46f438e2c0757f9fd --dataset-root data --run-dir experiments/lora-pilot
python scripts/train_voxcpm2.py --mode full --model-dir models/VoxCPM2 --model-version openbmb/VoxCPM2@7936080b41163874f38610f46f438e2c0757f9fd --dataset-root data --run-dir experiments/full-pilot
```

Start with LoRA before trying full fine-tuning. To run training, pass `--upstream-dir external/VoxCPM --preflight experiments/hardware.json --execute` with a new `--run-dir`. Training uses a single GPU (`cuda:0`) with native `bfloat16`. Full fine-tuning uses the upstream [VoxCPM v2.0.3 trainer](https://github.com/OpenBMB/VoxCPM/blob/19b6bf7590025418821a86dcb817504e0ad7e5df/scripts/train_voxcpm_finetune.py), which keeps AudioVAE frozen.

The launcher writes local-path copies of the manifests inside `--run-dir` for the upstream loader. To evaluate a LoRA checkpoint, rerun `scripts/generate_voxcpm2.py` with `--lora-dir path/to/checkpoint`. For a full fine-tuned checkpoint, point `--model-dir` at that checkpoint directory.

## 7. Listening evaluation

Score each clip on a 1 to 5 scale with `run_id`, `prompt_id`, `language`, `evaluator`, and `notes`:

| Aspect | What to rate |
| --- | --- |
| Naturalness | Fluency, rhythm, and pacing |
| Pronunciation / intelligibility | Word clarity and math terminology |
| Speaker similarity | Match to the target reference voice |
| Prosody / expression adherence | Alignment with the requested tone and tempo |

Report scores separately for Japanese and Indonesian and include baseline outputs across all ratings. If your training set is Japanese-only, check Indonesian outputs carefully for accent drift or pronunciation regression. Use ASR metrics (CER for Japanese, WER for Indonesian) and automatic speaker similarity only as secondary diagnostics alongside listening evaluation.

## 8. Training reports and notebooks

`scripts/plot_training_report.py` renders loss curves (diffusion, stop, and total loss), learning rate, gradient norm, peak VRAM, and optional held-out evaluation diagnostics into an offline HTML report, PNG/SVG charts, PDF, CSV, and `report-data.json`. It requires a fresh `--output-dir` and never runs training or inference.

For any instrumented run using `metrics.jsonl`:

```powershell
.\.venv\Scripts\python.exe scripts\plot_training_report.py `
  --run-dir experiments/my-run `
  --output-dir experiments/my-run-report
```

To include paired baseline-vs-adapter diagnostics (using `metrics.jsonl`, `run.json`, `summary-final.json`, `test.jsonl`, `peak-vram.json`, and `heldout-test-loss.json`), add `--evaluation-dir`:

```powershell
.\.venv\Scripts\python.exe scripts\plot_training_report.py `
  --run-dir experiments/voxcpm2/lora-main-20261211 `
  --evaluation-dir experiments/voxcpm2/zero-shot-readiness-20261211/lora-main-evaluation-20261211 `
  --output-dir experiments/my-paired-report
```

Matplotlib is pulled in through `requirements-gpu.txt`. `notebooks/dataset_audit.ipynb` and `notebooks/training_analysis.ipynb` provide read-only exploration of saved artifacts.
