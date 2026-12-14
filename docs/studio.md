# Yuuka TTS Studio

The Studio runs locally on the existing Python 3.11 / RTX 4090 environment. It
uses the same VoxCPM2 `generate(..., reference_wav_path=...)` controllable cloning
path as the completed evaluations.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\studio.py
```

Alternatively, `& '.\scripts\start_studio.ps1'` locates the project environment
automatically. Open **http://127.0.0.1:7860**. Change the port with `--port 7861`.
The existing `.venv` already contains Gradio 6.17.3; there is no setup or model
download step for this PC. A new installation can use the `studio` optional extra.

1. Enter Japanese or Indonesian text and choose its language label.
2. Choose the model family, then the completed optimizer update.
3. Select a Yuuka reference and optionally listen to its preview.
4. Start with CFG **2**, diffusion steps **10**, and seed **42**.
5. Generate, listen, and download the WAV or metadata JSON.

Language is recorded as metadata; VoxCPM2 infers speech from the text. No hidden
style prompt, text normalization, denoising, or loudness normalization is applied.
For long passages, use separate paragraphs. The local interface accepts up to
2,000 characters per request and keeps the evaluation generation cap of 512 frames.

## Models and preservation

`configs/models.json` is the inference registry. It points to one foundation in
`models/VoxCPM2/` and original adapter files in historical experiment directories.
It includes all readable retained checkpoints, not just the final checkpoints.
Identical adapter files are represented once, with every original path recorded
as an alias. Update numbers come from the saved scheduler, because older folder
names are zero-based and some final snapshots are one-based aliases.

The UI defaults to Foundation. Within the Maximum family, update 900 is the
default because the completed run selected it by validation diffusion loss;
300 and 950 are also selectable. This selection is not a listening-quality claim.

The foundation stays in GPU memory. Compatible LoRA configurations reuse it;
incompatible configurations trigger a fresh foundation load with the new adapter
structure. Every changed adapter is checked for complete keys, finite values,
matching shapes, SHA-256, and exact parameter contents after dtype conversion.
Foundation selection disables every LoRA layer. One lock and a single GPU queue
prevent concurrent requests from mixing adapters or random seeds.

Generated files use unique names under `experiments/studio/`. Each WAV has a JSON
sidecar with text, language, reference, checkpoint, weight hash, LoRA config,
settings, seed, runtime, latency, peak allocated VRAM, and load verification.
`experiments/studio-cache/` is Gradio's separate serving cache.

The local inventory is in `experiments/model-inventory-20261213/`. Its JSON includes
absolute paths, exact byte sizes, hashes, configuration and tensor shapes for all
checkpoints, including optimizer/scheduler state. The verification subdirectory
contains matched JP–ID samples and an offline listening page. Technical generation
checks do not establish naturalness or voice similarity.

To preserve the models on another drive, copy the foundation folder, desired
adapter directories with `lora_config.json`, the registry, references, and the
inventory receipt. Preserve full run folders for training reproducibility.
Adapters alone cannot synthesize speech. Optimizer/scheduler files are unnecessary
for inference but remain part of the preserved experiment history.

## Local operation

The server binds to loopback and disables Gradio sharing and analytics. It does
not upload audio or model weights. Stop it with Ctrl+C in its terminal; stopping
the server releases its cached model. Initial startup includes foundation hash
verification, model loading, and one initialization generation whose waveform is
not saved. The pinned runtime's first forward differed from later repeats in a
local test; warming it before serving requests restored repeatable seeded WAVs.
Subsequent compatible adapter changes avoid reloading the foundation.

Missing files, changed hashes, incompatible tensor shapes, and generation errors
are reported explicitly rather than silently substituting another model.

API behavior follows the installed [Gradio Blocks](https://www.gradio.app/docs/gradio/blocks)
and [Audio](https://www.gradio.app/docs/gradio/audio) interfaces.
