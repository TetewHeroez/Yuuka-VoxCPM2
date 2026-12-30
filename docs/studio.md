# Yuuka TTS Studio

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
3. Select a reference audio clip and optionally play its preview.
4. Start with CFG `2`, `10` diffusion steps, and seed `42`.
5. Generate, play back, and download the WAV or metadata JSON.

The language selection is metadata only; VoxCPM2 infers pronunciation from the input text. No hidden style prompt, text normalization, denoising, or loudness normalization is applied. For long passages, generate one paragraph at a time. The UI accepts up to 2,000 characters per request and keeps the evaluation cap of 512 frames.

## Models and registry

`configs/models.json` is the inference registry. It uses relative paths pointing to `models/VoxCPM2/`, local LoRA adapter files, and local reference WAVs (all excluded from Git). Identical adapter files appear once with duplicate checkpoint directories listed as aliases. Update numbers come from the saved scheduler state, since older checkpoint folder names are zero-based while final snapshots can be one-based aliases.

If you clone the repository without the local experiment archives, write a custom registry JSON containing only the foundation (and any checkpoints or reference WAVs you provide) and pass `--registry path/to/models.json`. To inventory local checkpoints automatically into a new registry file, run:

```powershell
python -m yuuka.models --output experiments/my-inventory --registry configs/my-models.json
```

The UI defaults to `LoRA Maximum` update `950` (`defaults.model_id` in `configs/models.json`, selected by listening review) when its local weights exist, and falls back to Foundation otherwise. Updates `300` and `900` remain selectable in the Maximum family. Lower validation loss does not prove better perceptual similarity or naturalness.

The foundation model stays resident in GPU memory. Compatible LoRA configs swap weights in place; incompatible configs reload the foundation with the matching adapter structure. Every adapter swap checks for complete keys, finite values, matching shapes, SHA-256 hash, and exact GPU parameter values after dtype conversion. Selecting Foundation disables all LoRA layers. A lock and single-item GPU queue prevent concurrent requests from mixing adapters or seeds.

Generated files are written with unique names under `experiments/studio/`. Each WAV has a sidecar JSON recording text, language, reference, checkpoint, weight hash, LoRA config, settings, seed, runtime, latency, peak allocated VRAM, and load verification. Gradio uses `experiments/studio-cache/` as its separate serving cache.

When backing up models to another drive, copy `models/VoxCPM2/`, the needed adapter directories (with `lora_config.json`), the registry JSON, reference WAVs, and the inventory receipt. Adapters alone cannot synthesize speech. Optimizer and scheduler files are only needed to resume or inspect training, not for inference.

## Local operation

The server binds to `127.0.0.1` and disables Gradio sharing and analytics. It does not upload audio or weights. Stop it with Ctrl+C to release GPU memory.

Startup verifies foundation hashes, loads the model, and runs one unsaved warm-up generation. On the pinned runtime, the first forward pass produced a slightly different waveform from repeated seeded runs; warming up before serving restores repeatable seeded WAVs. Later compatible adapter swaps do not reload the foundation.

Missing files, hash mismatches, incompatible tensor shapes, and generation errors fail loudly instead of silently substituting another model. API behavior follows the installed [Gradio Blocks](https://www.gradio.app/docs/gradio/blocks) and [Audio](https://www.gradio.app/docs/gradio/audio) interfaces.
