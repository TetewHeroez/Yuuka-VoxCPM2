# Product Requirements Document (PRD)

# Yuuka Multilingual TTS

**Version:** 0.1.0  
**Status:** Draft  
**Date:** 9 December 2026  
**Project Type:** AI Voice Model Development  
**Primary Foundation Model:** VoxCPM2  
**Initial Languages:** Japanese (JP) and Indonesian (ID)

---

## 1. Project Overview

Yuuka Multilingual TTS is an open-source-based voice model development project focused on creating a multilingual Text-to-Speech system that reproduces the vocal identity of Hayase Yuuka from Blue Archive.

The system will initially use VoxCPM2 as its foundation model and investigate voice cloning, speaker adaptation, and parameter-efficient fine-tuning to establish a consistent Yuuka voice identity across multiple languages.

The primary objective is to enable Yuuka to speak Japanese and Indonesian naturally while maintaining consistent vocal characteristics, including timbre, speaking style, and expressive delivery.

The project will also investigate controllable prosody to allow users to direct speaking pace, emotion, emphasis, and intonation.

This project is intended to become the voice-generation engine for the Yuuka Mathwife project.

## 2. Problem Statement

Existing Yuuka voice models primarily focus on Japanese speech synthesis.

Although existing VITS and RVC models can reproduce Yuuka's Japanese voice reasonably well, generating natural Indonesian speech remains challenging.

The main problems are:

1. Existing Japanese-specific models do not naturally support Indonesian text input.
2. Phonetic and pronunciation differences between Japanese and Indonesian can produce unnatural speech.
3. Voice identity may change when switching languages.
4. Emotional expression and prosody are not sufficiently controllable.
5. Existing voice-generation workflows do not provide a unified multilingual voice-generation pipeline.

A multilingual foundation model offers an opportunity to address these limitations without training an entirely new TTS architecture.

## 3. Project Goals

### Primary Goals

- Develop a multilingual Yuuka voice model based on VoxCPM2.
- Support Japanese and Indonesian text-to-speech generation.
- Preserve Yuuka's vocal identity across supported languages.
- Investigate speaker adaptation using original Yuuka voice recordings.
- Provide controllable emotional expression and speaking style.
- Evaluate whether LoRA fine-tuning improves voice similarity without degrading multilingual performance.

### Secondary Goals

- Support additional languages in the future.
- Develop reusable prosody presets.
- Provide a reproducible training and inference pipeline.
- Prepare an inference interface for integration with Yuuka Mathwife.
- Maintain experiment records and model versioning.

## 4. Non-Goals

The initial development will NOT focus on:

- Training a new TTS foundation model from scratch.
- Replacing VoxCPM2's multilingual language capabilities.
- Building a video-generation or animation system.
- Developing a complete frontend application.
- Replacing the existing VITS and RVC experiments.
- Achieving exact numerical F0 contour control in the first release.

These activities may be considered in future development stages.

## 5. Target Users and Use Cases

The primary user is the developer of Yuuka Mathwife.

Expected use cases:

### UC-01: Japanese TTS

Input Japanese text and generate natural Japanese speech using Yuuka's voice identity.

### UC-02: Indonesian TTS

Input Indonesian text and generate natural Indonesian speech while preserving Yuuka's vocal identity.

### UC-03: Multilingual Voice Consistency

Use the same Yuuka voice profile for both Japanese and Indonesian generation.

### UC-04: Expressive Speech Generation

Generate speech using different emotional and delivery instructions.

Examples:

- Calm mathematical explanation.
- Serious explanation.
- Curious reaction.
- Slightly embarrassed delivery.
- Tsundere expression.
- Excited reaction.

### UC-05: Batch Speech Generation

Generate multiple narration segments for mathematical videos.

## 6. Technical Foundation

### 6.1 Foundation Model

Use OpenBMB VoxCPM2.

Official resources:

- GitHub: https://github.com/OpenBMB/VoxCPM
- Hugging Face: https://huggingface.co/openbmb/VoxCPM2
- Documentation: https://voxcpm.readthedocs.io/

Relevant capabilities:

- 2 billion parameters.
- 30 supported languages.
- Japanese and Indonesian support.
- Controllable Voice Cloning.
- Voice Design.
- SFT and LoRA fine-tuning.
- Native 48 kHz audio output.
- Apache 2.0 license.

### 6.2 Model Architecture Strategy

The initial architecture will consist of:

**VoxCPM2 Foundation Model + Yuuka Voice Adaptation + Prosody Control**

The project should initially investigate a single shared Yuuka voice adaptation that works across Japanese and Indonesian.

Separate language-specific adapters should not be introduced unless evaluation demonstrates that a shared adapter is insufficient.

### 6.3 Voice Cloning Strategy

The initial inference method will use Controllable Voice Cloning.

Reference audio will be selected from:

1. Original Yuuka game recordings.
2. Existing VITS A0.
3. Existing VITS A1.

Original game recordings should be prioritized for the initial voice-identity benchmark.

VITS A0/A1 will remain available as comparison references.

Ultimate Cloning may also be evaluated separately, but should not be the default method for ordinary sentence-based TTS.

### 6.4 Fine-Tuning Strategy

Fine-tuning is conditional, not mandatory.

The development sequence must be:

1. Establish the original VoxCPM2 baseline.
2. Test zero-shot Yuuka voice cloning.
3. Evaluate Japanese and Indonesian generation.
4. Determine whether speaker similarity is insufficient.
5. If necessary, conduct a small LoRA fine-tuning experiment.
6. Compare the adapted model against the original baseline.
7. Retain the adaptation only if it improves the desired results without significant multilingual regression.

The first adaptation experiment should focus on speaker identity rather than teaching the foundation model a new language.

Prepare both LoRA and full-parameter fine-tuning configurations. LoRA remains the first adaptation experiment when the zero-shot benchmark shows a need for it. GPU inference, zero-shot benchmarks, LoRA, and full fine-tuning run on the campus PC. The Windows laptop is used for development, dataset preparation, CPU transcription, and validation. Verify the campus hardware before choosing GPU settings or staging model weights. Obtain explicit approval before launching training. See the [campus deployment guide](docs/deploy-kampus.md).

## 7. Dataset Requirements

### 7.1 Existing Data

The project currently has original Japanese voice recordings from Hayase Yuuka.

The available material includes:

- Original outfit recordings.
- Pajamas outfit recordings.
- Tracksuit outfit recordings.
- Original audio archive.
- Transcript list containing audio-to-text mappings.

The initial inventory contains 445 audio recordings, with 368 transcript mappings identified and 77 recordings requiring further transcription or verification.

- In-game voice dataset and transcripts. [Blue Archive Voice Data on ModelScope](https://www.modelscope.cn/datasets/Kara251/blue-archive-voice-data/tree/master/transcripts)
- ASMR source A, the primary recording `Yuuka_ASMR.m4a`. [Bilibili BV1JU411F78r](https://www.bilibili.com/video/BV1JU411F78r/)
- ASMR source B, the comparison recording `Yuuka_ASMR_BV18_p1.m4a`. [Bilibili BV18G411p78j](https://www.bilibili.com/en/video/BV18G411p78j/)

The primary ASMR source is `data/raw/asmr/Yuuka_ASMR.m4a`. It received three of five preferences when the user's choice of A was decoded against the per-pair blind mapping. Prioritize this source for ASMR preprocessing, transcription, and segmentation. Preserve both original M4A files. The comparison experiment is closed. [ASMR source configuration](configs/asmr.json) · [Comparison report](experiments/audio_source_comparison/comparison_report.md)

### 7.2 Data Preparation

All original recordings must remain unchanged.

Preprocessing should generate separate processed copies.

Required operations:

- Audio metadata inspection.
- Transcript-to-audio validation.
- Duration analysis.
- Sample-rate inspection.
- Silence detection.
- Noise and clipping assessment.
- Transcript correction.
- Train/validation/test splitting.
- Audio conversion for model compatibility.

### 7.3 Training Manifest

Convert the existing transcript list into the JSONL format required by VoxCPM2.

Example:

```json
{"audio":"data/processed/yuuka_001.wav","text":"先生、今日もよろしくお願いします。"}
{"audio":"data/processed/yuuka_002.wav","text":"ここが重要です。","ref_audio":"data/references/yuuka_reference.wav"}
```

Audio and transcript pairs must be verified before entering the training manifest.

### 7.4 Dataset Quality

The original dataset must not be deleted when samples are excluded from training.

Instead, samples should be assigned eligibility statuses:

- Eligible.
- Needs transcript correction.
- Needs audio processing.
- Unsuitable for training.
- Reference candidate.
- Evaluation candidate.

Keep outfit information as metadata.

### 7.5 Multilingual Considerations

The current Yuuka dataset is Japanese-only.

Indonesian generation will initially rely on VoxCPM2's existing multilingual capabilities.

Japanese-only fine-tuning must be evaluated for possible degradation of Indonesian pronunciation and voice consistency.

Do not assume that Japanese speaker adaptation automatically improves Indonesian generation.

For ASMR, generate draft transcripts with timestamps relative to the full recording. Review the text, segment boundaries, background noise, and speaker before selecting any clips for a training manifest.

## 8. Functional Requirements

| ID    | Requirement                              | Priority |
| ----- | ---------------------------------------- | -------- |
| FR-01 | Load VoxCPM2 locally                     | Critical |
| FR-02 | Generate Japanese speech                 | Critical |
| FR-03 | Generate Indonesian speech               | Critical |
| FR-04 | Support Yuuka voice references           | Critical |
| FR-05 | Preserve voice identity across languages | Critical |
| FR-06 | Accept style and emotion instructions    | High     |
| FR-07 | Support configurable generation seed     | High     |
| FR-08 | Generate WAV output                      | Critical |
| FR-09 | Support batch generation                 | Medium   |
| FR-10 | Support LoRA adapters                    | High     |
| FR-11 | Record generation metadata               | High     |
| FR-12 | Provide an integration interface         | Medium   |

### 8.1 Generation Interface

The intended generation interface should accept:

- Text.
- Language metadata.
- Voice reference profile.
- Style instruction.
- Generation seed.
- Output path.

Conceptual interface:

```python
generate(
    text="Hari ini kita belajar matematika.",
    language="id",
    voice_profile="yuuka_original",
    style="calm_explanatory",
    seed=42
)
```

The language field is application-level metadata for validation and preprocessing. VoxCPM2 does not require an explicit language token for its supported languages.

### 8.2 Output

Each generation should produce:

- WAV audio.
- Generation metadata.
- Model version.
- Reference profile.
- Language.
- Style instruction.
- Seed.
- Generation configuration.

## 9. Prosody and Expression Control

Prosody control is an important feature of this project.

The initial implementation will use VoxCPM2's natural-language control instructions.

Required expression categories:

| Category    | Description                      |
| ----------- | -------------------------------- |
| Neutral     | Normal conversational speech     |
| Calm        | Gentle and relaxed               |
| Serious     | Controlled and deliberate        |
| Curious     | Questioning and interested       |
| Surprised   | Expressive reaction              |
| Embarrassed | Slightly shy delivery            |
| Tsundere    | Playfully annoyed or embarrassed |
| Excited     | Energetic delivery               |

### Prosody Development

The project should develop reusable prosody presets.

Example:

```text
calm_explanatory:
A calm, gentle, medium-paced
explanatory delivery.

serious:
A serious, composed voice with
deliberate pacing.

tsundere:
A slightly embarrassed, mildly annoyed,
playful feminine delivery.
```

The system should evaluate whether similar instructions produce comparable expressive intent across Japanese and Indonesian.

Important limitation:

Natural-language control does not provide guaranteed numerical pitch-curve control.

Precise F0 manipulation, word-level emphasis alignment, and time-dependent intonation control are future research features.

## 10. Evaluation Requirements

Evaluation must compare the original VoxCPM2 model against any Yuuka-adapted version.

### 10.1 Language Quality

Evaluate:

- Japanese pronunciation.
- Indonesian pronunciation.
- Speech intelligibility.
- Naturalness.
- Language-specific accent quality.

### 10.2 Voice Identity

Evaluate:

- Timbre similarity.
- Vocal brightness and depth.
- Perceived speaker consistency.
- Similarity between Japanese and Indonesian outputs.

### 10.3 Expression Quality

Evaluate:

- Emotion instruction adherence.
- Speaking pace.
- Emphasis.
- Intonation.
- Natural transitions between sentences.

### 10.4 Benchmark Design

Use equivalent semantic content in both languages.

Each benchmark should include:

- Neutral sentences.
- Explanatory sentences.
- Questions.
- Emotional reactions.
- Mathematical terminology.

Use consistent reference audio, generation configuration, and random seeds when comparing models.

Generate multiple samples where necessary to account for stochastic variation.

### 10.5 Evaluation Metrics

Use a combination of:

- Human listening evaluation.
- WER/CER using language-appropriate ASR.
- Speaker similarity measurements.
- Prosody instruction adherence.
- Cross-language consistency.

Automated metrics must not replace subjective listening evaluation.

## 11. Acceptance Criteria

The first stable release should satisfy the following:

1. VoxCPM2 can generate Japanese and Indonesian speech.
2. Both languages can use the same Yuuka voice profile.
3. Both outputs retain recognizably consistent vocal characteristics.
4. Speech is intelligible and reasonably natural in both languages.
5. Style instructions produce distinguishable expressive outputs.
6. Generation is reproducible through saved configurations.
7. Model adaptation does not introduce unacceptable language regression.
8. The system can generate WAV files ready for Yuuka Mathwife integration.

Final human evaluation targets apply separately to Japanese and Indonesian:

- Naturalness: at least 4/5.
- Voice identity similarity: at least 4/5.
- Language intelligibility: at least 4/5.
- Expression adherence: at least 4/5.

Each language must reach at least 4/5 in every category. Preserve baseline results at any score. Report a result as meeting the release target only after listening evaluation.

The project owner leads the listening evaluation for voice similarity, expression, and Indonesian naturalness. The owner can perform initial Japanese evaluation. Include a competent Japanese speaker in the final assessment when available.

If LoRA adaptation fails to improve the overall result, the original VoxCPM2 with a curated reference audio remains an acceptable deployment candidate.

## 12. Development Roadmap

### Phase 0 — Repository Setup

- Create project repository.
- Prepare Python environment.
- Establish configuration management.
- Prepare documentation.
- Set up data and model storage.

Deliverable: Reproducible project structure.

### Phase 1 — VoxCPM2 Baseline

- Install VoxCPM2.
- Download foundation model.
- Verify inference.
- Generate Japanese speech.
- Generate Indonesian speech.
- Record baseline outputs.

Deliverable: Working multilingual TTS baseline.

### Phase 2 — Yuuka Zero-Shot Cloning

- Prepare original Yuuka reference candidates.
- Compare different voice references.
- Compare VITS A0/A1 references.
- Test Japanese and Indonesian with the same references.
- Evaluate timbre consistency.

Deliverable: Best-performing Yuuka reference profile.

### Phase 3 — Dataset Preparation

- Validate all available audio files.
- Complete transcript mappings.
- Perform audio quality analysis.
- Prepare metadata and annotations.
- Generate training manifests.
- Create train/validation/test splits.

Deliverable: Verified Yuuka dataset.

### Phase 4 — Yuuka Speaker Adaptation

- Prepare LoRA configuration.
- Run a small pilot experiment.
- Monitor training and validation.
- Generate checkpoints.
- Compare adapted and original models.
- Evaluate multilingual regression.

Deliverable: Yuuka LoRA adapter, if beneficial.

### Phase 5 — Multilingual Evaluation

- Compare Japanese and Indonesian outputs.
- Evaluate voice identity consistency.
- Evaluate language-specific pronunciation.
- Test emotional expression.
- Investigate any degradation.

Deliverable: Multilingual evaluation report.

### Phase 6 — Prosody Development

- Build reusable expression presets.
- Test cross-language style consistency.
- Evaluate pitch direction and speaking pace.
- Investigate advanced F0 control.

Deliverable: Yuuka prosody control module.

### Phase 7 — Integration

- Prepare inference interface.
- Implement voice profile management.
- Support batch narration.
- Integrate with Yuuka Mathwife.
- Document deployment.

Deliverable: Usable multilingual Yuuka voice engine.

## 13. Non-Functional Requirements

### Reproducibility

Every experiment must record:

- Model version.
- Configuration.
- Random seed.
- Dataset version.
- Reference audio.
- Checkpoint.
- Output location.

### Modularity

Inference, preprocessing, training, evaluation, and prosody control must be separated into independent modules.

### Storage

Large model weights, checkpoints, raw audio, and generated audio must not be committed to Git.

### Compatibility

Use Python 3.11 as the initial development environment, with dependencies pinned after successful installation.

### Maintainability

Scripts should be configurable and avoid hard-coded absolute paths.

## 14. Risks and Constraints

### Technical Risks

- Cross-language voice identity may not remain consistent.
- Japanese-only adaptation may affect Indonesian performance.
- Small datasets may overfit.
- Style instructions may not produce deterministic results.
- GPU memory requirements may limit training options.

### Data and Licensing Risks

Original Blue Archive voice recordings must be treated as copyrighted third-party material.

The project must document their origin and usage restrictions.

Do not redistribute raw recordings, derived datasets, or voice-model artifacts without verifying the relevant permissions.

The use of AI-generated character voices should be transparent and must not be used for deceptive impersonation.

## 15. Final Deliverables

The project should eventually produce:

1. A reproducible VoxCPM2 inference environment.
2. A verified Yuuka voice-reference collection.
3. A structured and documented Yuuka dataset.
4. A multilingual evaluation benchmark.
5. A Yuuka voice adaptation adapter, if successful.
6. A reusable prosody-control module.
7. A documented inference interface.
8. Integration-ready voice assets for Yuuka Mathwife.

---

## 16. Core Development Principle

The primary objective is NOT to create a dataset or fine-tune a model simply because training is available.

The objective is to develop a high-quality multilingual voice system that can reproduce Hayase Yuuka's vocal identity across Japanese, Indonesian, and potentially additional languages.

Every technical decision must be evaluated against this objective.

**One Yuuka voice identity. Multiple languages. Consistent expression.**
