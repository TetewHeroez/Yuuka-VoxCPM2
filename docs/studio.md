# Yuuka TTS Studio

The interface uses English, including Gradio's upload and playback controls. The Language selector applies to the speech request. It leaves the interface language and reference transcripts unchanged.

Yuuka TTS Studio is a local Gradio interface for generating Japanese and Indonesian speech using VoxCPM2 `generate(..., reference_wav_path=...)` controllable cloning. It runs on Python 3.11 with a CUDA GPU (tested on an RTX 4090 24 GB).

After setting up the GPU environment and downloading `models/VoxCPM2/` (see [deployment.md](deployment.md)), install the Studio extra:

```powershell
python -m pip install -e ".[studio]"
```

This pins Gradio `6.17.3`. Launch from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\studio.py
```

Alternatively, run `& '.\scripts\start_studio.ps1'` from any directory in PowerShell, or `python scripts/studio.py` on Linux/macOS. Open `http://127.0.0.1:7860`. Use `--port 7861` to change the port, `--registry` to pass a custom registry JSON, or `--output` to change the output directory.

1. Enter Japanese or Indonesian text and pick its language label.
2. Choose a model family and optimizer update checkpoint.
3. Select a generation mode (`controllable_cloning`, `ultimate_cloning`, or `voice_design`).
4. Pick a built-in Yuuka reference or upload a custom reference WAV (not used in Voice Design). For Ultimate Cloning, verify or enter the exact reference transcript.
5. In Controllable Cloning and Voice Design, choose `auto` or one of 18 style presets from `yuuka.prosody.STYLE_PRESETS`, optionally combine `Speaking pace` and `Intonation / energy`, click `Auto from text` to fill them automatically from JP/ID text cues, or edit the English instruction directly.
6. Open `Advanced settings` if you want to change CFG (default `2`), diffusion steps (default `10`), seed (default `42`), text normalization (default off), or max frame length (default `512`).
7. Generate, play back, and download the WAV or metadata JSON.

The language selection is metadata only for VoxCPM2 and guides the offline rule-based `auto` prosody helper. In Controllable Cloning and Voice Design, non-empty instructions are sent as `(instruction)text` without parentheses inside the instruction; `neutral` with blank pace/intonation/instruction sends no control prompt. Ultimate Cloning continues from the reference audio and transcript and disables style controls. Reference denoising stays off in offline mode. For long passages, generate one paragraph at a time. The UI accepts up to 2,000 characters per request.

## Private Hugging Face Space

The [Space launcher](../space/app.py) uses the desktop Gradio interface and inference code. It preloads the pinned VoxCPM2 foundation at startup and requests [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) when you select **Generate speech**. The first request can take longer. Generation uses your Hugging Face quota. Save any WAVs or metadata you want to keep before the Space restarts.

Run the local check from the project root. It verifies Maximum 950 and the five reference recordings against the original registry. The command without arguments makes no network requests.

```powershell
.\.venv\Scripts\python.exe space\deploy.py
```

For a new private Space, sign in locally with a [Hugging Face token](https://huggingface.co/settings/tokens) that can create and write your personal Space. Enter it at the hidden login prompt. Replace `YOUR_USERNAME` with your Hugging Face handle.

```powershell
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\python.exe space\deploy.py --publish YOUR_USERNAME
```

The publisher creates `YOUR_USERNAME/Yuuka-TTS-Studio` and checks its visibility and ZeroGPU request before uploading. It refuses an existing repository, a different account, public access or paid hardware. If Hugging Face rejects the hardware request, check your account eligibility. A successful upload still requires a successful Space build. Open the returned URL and generate a short sentence to verify the hosted app.

The package includes the Studio source, a reduced registry containing the LoRA settings and five transcripts, one adapter and the five WAVs. The foundation is fetched from the Hub. To inspect a local copy, use `--output outputs/private-space` with a new directory. Keep the package private.

## Google Colab and Drive

Open [colab_studio.ipynb](../notebooks/colab_studio.ipynb) in Google Colab and select **Runtime -> Change runtime type -> T4 GPU**. GPU availability varies. On a free managed runtime, set `LAUNCH_STUDIO = False` in the settings cell. This generates a WAV and plays it inside the notebook. Edit `text` and `language` in the last cell for another sentence. [Colab restricts primary use through a web UI on free managed runtimes](https://research.google.com/colaboratory/faq.html#limitations-and-restrictions).

### One-time upload

Create a dedicated folder in My Drive. Keep the two adapter files together. The weights take about 72 MB for a rank-32 Yuuka adapter. For several adapters, use one subfolder per checkpoint.

```text
MyDrive/Yuuka-VoxCPM2/
  maximum-950/
    lora_weights.safetensors
    lora_config.json
  references/
    game_original_lobby_5_native.wav
```

For the local Maximum 950 adapter, both files are in `experiments/voxcpm2/lora-maximum-20261212/checkpoints/step_0000949/`. Find reference WAV paths in the `references` list in [configs/models.json](../configs/models.json). Upload only files you can use and share with anyone who has the Studio link. Leave the foundation, optimizer, scheduler, and training logs on your PC.

### Run a session

1. Run the six cells in order. Authorize the Drive mount and check `DRIVE_ASSETS_DIR`. An empty folder is valid.
2. The notebook clones the configured repository or runs `git pull --ff-only`. The setup cell checks the VoxCPM 2.0.3 commit, keeps Colab's CUDA PyTorch build and selects a [compatible TorchCodec version](https://github.com/meta-pytorch/torchcodec#installing-torchcodec).
3. The [pinned snapshot download](https://huggingface.co/docs/huggingface_hub/en/guides/download#download-an-entire-repository) places the foundation in `/content/Yuuka-VoxCPM2/models/VoxCPM2`. On a T4, a temporary FP16 config links to the same weights. The original snapshot stays intact. Expect slower generation than on an RTX 4090. Try a short sentence with CFG 2, 10 steps and seed 42 first.
4. On a runtime that permits web UI use, leave `LAUNCH_STUDIO = True` to start Studio with `--share`. Open the printed `gradio.live` URL and keep the last cell running. Anyone with the link can preview registered references, generate speech and download results. Stop the cell to close the server.

To try the launcher before the changes are on GitHub, upload the notebook to Colab and run through the install cell. In the Colab Files panel, replace `models.py` and `studio.py` inside `/content/Yuuka-VoxCPM2/yuuka/` with your local versions from `yuuka/`. Continue with the download and launch cells. These temporary files disappear when Colab deletes the VM.

With `SAVE_OUTPUTS_TO_DRIVE = True`, each launch saves WAVs and JSON metadata in a new folder under `MyDrive/Yuuka-Studio-Outputs/`. Set it to `False` to use temporary storage under `/content/Yuuka-Studio-Outputs/`. Keeping outputs outside the asset folder prevents future scans from treating generated audio as references.

### Portable registry

The final cell rebuilds `/content/colab-models.json` atomically. To index a standalone folder yourself, run the same command from the project root with paths for your machine.

```sh
python -m yuuka.models --foundation-dir models/VoxCPM2 --assets-dir /content/drive/MyDrive/Yuuka-VoxCPM2 --output-registry /content/colab-models.json
```

The builder reads nested folders and checks LoRA matrix pairs and ranks. The preferred adapter in `configs/models.json` wins when its SHA-256 matches. Otherwise the first adapter in path order is selected. Foundation is always available and becomes the default when there are no adapters.

For Ultimate Cloning, the builder matches each WAV by SHA-256 to the transcripts in `configs/models.json`. Renaming a file preserves the match. Editing or re-encoding it changes the hash. Supply the exact transcript for an unknown WAV, or pass `--reference-metadata` with a JSON file containing a `references` list of `sha256` and `text` values. Without WAVs, upload a reference in Studio or choose Voice Design and enter a voice description. The notebook-only sample uses the first available reference and otherwise runs without one.

## Models and registry

`configs/models.json` is the inference registry. It uses relative paths pointing to `models/VoxCPM2/`, local LoRA adapter files, and local reference WAVs (all excluded from Git). Identical adapter files appear once with duplicate checkpoint directories listed as aliases. Update numbers come from the saved scheduler state, since older checkpoint folder names are zero-based while final snapshots can be one-based aliases.

If you clone the repository without the local experiment archives, write a custom registry JSON containing only the foundation (and any checkpoints or reference WAVs you provide) and pass `--registry path/to/models.json`. To inventory local checkpoints automatically into a new registry file, run:

```powershell
python -m yuuka.models --output experiments/my-inventory --registry configs/my-models.json
```

The UI defaults to `LoRA Maximum` update `950` (`defaults.model_id` in `configs/models.json`, selected by listening review) when its local weights exist, and falls back to Foundation otherwise. Updates `300` and `900` remain selectable in the Maximum family. Lower validation loss does not prove better perceptual similarity or naturalness.

The foundation model stays resident in GPU memory. Compatible LoRA configs swap weights in place; incompatible configs reload the foundation with the matching adapter structure. Every adapter swap checks for complete keys, finite values, matching shapes, SHA-256 hash, and exact GPU parameter values after dtype conversion. Selecting Foundation disables all LoRA layers. A lock and single-item GPU queue prevent concurrent requests from mixing adapters or seeds.

Generated files are written with unique names under `experiments/studio/`. Each WAV has a sidecar JSON recording text, mode, requested and resolved style, pace, intonation, style instruction, auto-prosody reason, model input, optional Ultimate Cloning prompt text, language, reference, checkpoint, weight hash, LoRA config, settings, seed, runtime, latency, peak allocated VRAM, and load verification. Gradio uses `experiments/studio-cache/` as its separate serving cache.

When backing up models to another drive, copy `models/VoxCPM2/`, the needed adapter directories (with `lora_config.json`), the registry JSON, reference WAVs, and the inventory receipt. Adapters alone cannot synthesize speech. Optimizer and scheduler files are only needed to resume or inspect training, not for inference.

## Local operation

The desktop server binds to `127.0.0.1` by default. Sharing and analytics are off. `--server-name` changes the bind address and `--share` explicitly requests a public Gradio link. The Studio process keeps `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` in both cases. Stop it with Ctrl+C to release GPU memory.

Startup verifies foundation hashes and loads the model. When a registered reference is available, Studio runs one unsaved warm-up generation. This improved repeatability in the desktop tests. Later compatible adapter swaps do not reload the foundation.

Missing files, hash mismatches, incompatible tensor shapes, and generation errors fail loudly instead of silently substituting another model. API behavior follows the installed [Gradio Blocks](https://www.gradio.app/docs/gradio/blocks) and [Audio](https://www.gradio.app/docs/gradio/audio) interfaces.
