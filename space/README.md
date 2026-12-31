---
title: Yuuka TTS Studio
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.17.3
python_version: "3.12"
app_file: app.py
models:
  - openbmb/VoxCPM2
preload_from_hub:
  - openbmb/VoxCPM2 config.json,model.safetensors,audiovae.pth,tokenizer.json,special_tokens_map.json,tokenizer_config.json 7936080b41163874f38610f46f438e2c0757f9fd
---

# Yuuka TTS Studio

This private Gradio Space runs VoxCPM2 with the Maximum 950 adapter or the original foundation.
Choose a reference, enter Japanese or Indonesian text and select **Generate speech**.
The app requests ZeroGPU time for generation. The first request may take longer.
Download any WAVs and metadata you want to keep. Runtime storage is temporary.

Keep this Space private. The adapter and reference recordings are for personal evaluation.
