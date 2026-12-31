"""Preview or generate JP/ID WAVs using a local VoxCPM2 model."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from yuuka.runtime import (
    VOXCPM2_SAMPLE_RATE,
    VOXCPM_VERSION,
    check_cuda_device,
    check_local_model,
    check_voxcpm_version,
    json_object,
    sha256_file,
)


from yuuka.prosody import (
    INTONATION_OPTIONS,
    PACE_OPTIONS,
    STYLE_PRESETS,
    compose_style_instruction,
)

STYLES = STYLE_PRESETS
LANGUAGES = ("ja", "id")
GENERATION_MODES = ("controllable_cloning", "ultimate_cloning", "voice_design")


def format_style_input(text, style='neutral', style_instruction=None):
    result = compose_style_instruction(
        text,
        style=style,
        custom_instruction=style_instruction,
    )
    return result['style'], result['style_instruction'], result['model_input']


class InferenceSession:
    """One serialized GPU session with a shared foundation and verified adapter swaps."""

    def __init__(self, registry=None, output_dir=None):
        from threading import RLock
        from yuuka.models import load_registry
        from yuuka.runtime import PROJECT_ROOT
        self.registry = registry or load_registry()
        self.entries = {entry['id']: entry for entry in self.registry['models']}
        self.references = {entry['id']: entry for entry in self.registry['references']}
        self.output_dir = Path(output_dir or PROJECT_ROOT / 'experiments/studio').resolve()
        # Generated files must never be written inside a historical run or model tree.
        protected = [PROJECT_ROOT / name for name in ('models', 'data', 'external', 'experiments/voxcpm2')]
        if any(self.output_dir == path or path in self.output_dir.parents for path in protected):
            raise ValueError('Choose a new output directory outside historical artifacts')
        self.lock = RLock()
        self.model = None
        self.signature = None
        self.active_id = None
        self.loaded_id = None
        self.load_count = 0
        self.verification = None
        self.foundation_verified = False
        self.warmup_seconds = 0.0

    def preload(self, model_id):
        """Prepare model weights before a ZeroGPU worker can run inference."""
        with self.lock:
            if self.model is None:
                self._load_foundation(self.entries[model_id]['lora_config'], warmup=False)

    def _load_foundation(self, config, *, warmup=True):
        import gc
        import torch
        from voxcpm import VoxCPM
        from voxcpm.model.voxcpm2 import LoRAConfig
        from yuuka.models import resolve
        self.model = None
        self.active_id = self.loaded_id = None
        gc.collect()
        torch.cuda.empty_cache()
        directory = resolve(self.registry['foundation']['path'])
        check_local_model(directory)
        if not self.foundation_verified:
            for path, digest in self.registry['foundation']['files'].items():
                if sha256_file(resolve(path)) != digest:
                    raise ValueError(f'Foundation integrity mismatch: {path}')
            self.foundation_verified = True
        self.model = VoxCPM(voxcpm_model_path=str(directory), enable_denoiser=False,
                           optimize=False, device='cuda:0', lora_config=LoRAConfig(**config) if config else None)
        self.model.tts_model.eval()
        self.signature = json.dumps(config, sort_keys=True)
        self.load_count += 1
        # The pinned runtime's first forward differs from later repeated forwards.
        # Warm its inference kernels once; never save this initialization waveform.
        import time
        first_reference = next(iter(self.references.values()), None)
        if warmup and first_reference:
            reference = resolve(first_reference['path'])
            if sha256_file(reference) != first_reference['sha256']:
                raise ValueError('Reference integrity mismatch during initialization')
            self.model.set_lora_enabled(False)
            started = time.perf_counter()
            with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
                torch.manual_seed(42)
                self.model.generate(text='先生、一緒に計算を確認しましょう。', reference_wav_path=str(reference),
                                    cfg_value=2.0, inference_timesteps=10, min_len=2, max_len=512,
                                    normalize=False, denoise=False, retry_badcase=True,
                                    retry_badcase_max_times=3, retry_badcase_ratio_threshold=6.0)
            torch.cuda.synchronize()
            self.warmup_seconds = time.perf_counter() - started

    def _set_enabled(self, enabled):
        self.model.set_lora_enabled(enabled)
        if hasattr(self.model.tts_model, '_iter_lora_modules'):
            states = [module.enabled for module in self.model.tts_model._iter_lora_modules()]
            if any(state != enabled for state in states):
                raise RuntimeError('LoRA layer enable/disable verification failed')
            return len(states)
        return None

    def select(self, model_id):
        """Disable adapters for foundation; verify all tensors when changing adapters."""
        import torch
        from safetensors.torch import load_file
        from yuuka.models import resolve
        with self.lock:
            entry = self.entries[model_id]
            config = entry['lora_config']
            if self.model is None:
                # Pre-create the common adapter structure even when foundation is selected.
                initial = config or next((e['lora_config'] for e in self.entries.values() if e['lora_config']), None)
                self._load_foundation(initial)
            elif config and json.dumps(config, sort_keys=True) != self.signature:
                self._load_foundation(config)
            if not config:
                layer_count = self._set_enabled(False)
                self.active_id = model_id
                self.verification = {'adapter_enabled': False, 'all_adapter_layers_disabled': True,
                                     'checked_adapter_layers': layer_count,
                                     'foundation_hashes_verified': self.foundation_verified}
                return self.verification
            try:
                path = resolve(entry['weights'])
                if sha256_file(path) != entry['sha256']:
                    raise ValueError(f'Checkpoint integrity mismatch: {path}')
                if self.loaded_id != model_id:
                    incoming = (load_file(str(path), device='cpu') if path.suffix == '.safetensors'
                                else torch.load(path, weights_only=True, map_location='cpu'))
                    incoming = incoming.get('state_dict', incoming)
                    parameters = {key: value for key, value in self.model.tts_model.named_parameters() if 'lora_' in key}
                    if set(incoming) != set(parameters):
                        raise ValueError('Adapter keys do not exactly match the configured model')
                    for key, value in incoming.items():
                        if value.shape != parameters[key].shape or not torch.isfinite(value).all():
                            raise ValueError(f'Invalid adapter tensor: {key}')
                    loaded, skipped = self.model.load_lora(str(path))
                    if skipped or set(loaded) != set(incoming):
                        raise ValueError('Incomplete adapter load')
                    # Verify the actual GPU parameters after conversion to the model dtype.
                    for key, value in incoming.items():
                        if not torch.equal(parameters[key].detach().cpu(), value.to(dtype=parameters[key].dtype)):
                            raise ValueError(f'Loaded parameter mismatch: {key}')
                    self.loaded_id = model_id
                layer_count = self._set_enabled(True)
                self.active_id = model_id
                self.verification = {'adapter_enabled': True, 'weights_sha256': entry['sha256'],
                                     'checked_adapter_layers': layer_count,
                                     'verified_tensor_count': entry['tensor_count'],
                                     'exact_match_after_dtype_conversion': True,
                                     'foundation_hashes_verified': self.foundation_verified}
                return self.verification
            except Exception:
                self.model.set_lora_enabled(False)
                self.active_id = self.loaded_id = None
                self.verification = None
                raise

    def generate(self, text, language, model_id, reference_id=None, cfg=2.0, steps=10, seed=42,
                 style='neutral', style_instruction=None, pace='auto', intonation='auto',
                 mode='controllable_cloning', custom_reference_path=None, prompt_text=None,
                 normalize=False, max_len=512):
        import time
        import uuid
        from datetime import datetime, timezone
        import numpy as np
        import soundfile as sf
        import torch
        from yuuka.models import resolve
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ValueError('Enter between 1 and 2000 characters; split longer passages into paragraphs.')
        if mode not in GENERATION_MODES:
            raise ValueError(f'Unsupported generation mode: {mode}')
        if language not in LANGUAGES or not math.isfinite(float(cfg)) or not 0 < float(cfg) <= 10:
            raise ValueError('Unsupported language or CFG (use 0 < CFG <= 10)')
        if int(steps) != steps or not 1 <= steps <= 100 or int(seed) != seed or not 0 <= seed < 2**32:
            raise ValueError('Steps must be 1–100 and seed an integer in 0–4294967295')
        if int(max_len) != max_len or not 1 <= int(max_len) <= 4096:
            raise ValueError('Max length must be an integer in 1–4096 frames')
        clean_text = text.strip()
        resolved_prompt_text = None
        if mode == 'ultimate_cloning':
            prosody = {
                'requested_style': style,
                'style': 'none',
                'pace': 'auto',
                'intonation': 'auto',
                'style_instruction': '',
                'model_input': clean_text,
                'auto_reason': 'disabled_in_ultimate_cloning',
            }
        else:
            prosody = compose_style_instruction(
                clean_text,
                language=language,
                style=style,
                pace=pace,
                intonation=intonation,
                custom_instruction=style_instruction,
            )
            if mode == 'voice_design' and not prosody['style_instruction']:
                raise ValueError('Voice Design requires a voice or style description')
        with self.lock:
            started = time.perf_counter()
            verification = dict(self.select(model_id))
            load_seconds = time.perf_counter() - started
            used_ref_id = None
            reference_path = None
            reference_sha = None
            if mode != 'voice_design':
                if custom_reference_path:
                    reference_path = Path(custom_reference_path).resolve()
                    if not reference_path.is_file():
                        raise ValueError(f'Uploaded reference audio is missing: {reference_path}')
                    reference_sha = sha256_file(reference_path)
                    used_ref_id = 'custom_upload'
                    resolved_prompt_text = (prompt_text or '').strip() or None
                else:
                    if reference_id not in self.references:
                        raise ValueError(f'Unknown reference ID: {reference_id}')
                    reference = self.references[reference_id]
                    reference_path = resolve(reference['path'])
                    reference_sha = reference['sha256']
                    if sha256_file(reference_path) != reference_sha:
                        raise ValueError('Reference audio integrity mismatch')
                    used_ref_id = reference_id
                    resolved_prompt_text = (prompt_text or '').strip() or (reference.get('text') or '').strip() or None
            if mode == 'ultimate_cloning' and not resolved_prompt_text:
                raise ValueError('Ultimate Cloning requires the transcript of the reference audio')
            random.seed(int(seed))
            np.random.seed(int(seed))
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.reset_peak_memory_stats()
            settings = {'cfg_value': float(cfg), 'inference_timesteps': int(steps),
                        'min_len': 2, 'max_len': int(max_len), 'normalize': bool(normalize), 'denoise': False,
                        'retry_badcase': True, 'retry_badcase_max_times': 3, 'retry_badcase_ratio_threshold': 6.0}
            gen_kwargs = dict(settings)
            if mode == 'controllable_cloning':
                gen_kwargs['reference_wav_path'] = str(reference_path)
            elif mode == 'ultimate_cloning':
                gen_kwargs['reference_wav_path'] = str(reference_path)
                gen_kwargs['prompt_wav_path'] = str(reference_path)
                gen_kwargs['prompt_text'] = resolved_prompt_text
            started = time.perf_counter()
            with torch.inference_mode():
                waveform = self.model.generate(text=prosody['model_input'], **gen_kwargs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
                raise ValueError('Generated waveform is empty or nonfinite')
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            output = self.output_dir / f'{stamp}_{model_id}_{language}_{uuid.uuid4().hex[:8]}.wav'
            entry = self.entries[model_id]
            record = {'created_at': datetime.now(timezone.utc).isoformat(), 'text': clean_text,
                      'mode': mode, 'requested_style': prosody['requested_style'],
                      'style': prosody['style'], 'pace': prosody['pace'],
                      'intonation': prosody['intonation'],
                      'style_instruction': prosody['style_instruction'],
                      'auto_reason': prosody['auto_reason'],
                      'model_input': prosody['model_input'],
                      'prompt_text': resolved_prompt_text if mode == 'ultimate_cloning' else None,
                      'language': language, 'model_id': model_id, 'completed_update': entry['update'],
                      'foundation': str(resolve(self.registry['foundation']['path'])),
                      'checkpoint': str(resolve(entry['weights'])) if entry['weights'] else None,
                      'lora_config': entry['lora_config'], 'load_verification': verification,
                      'reference_id': used_ref_id,
                      'reference_path': str(reference_path) if reference_path else None,
                      'reference_sha256': reference_sha, 'seed': int(seed), 'settings': settings,
                      'sample_rate': self.model.tts_model.sample_rate,
                      'duration_seconds': len(waveform) / self.model.tts_model.sample_rate,
                      'generation_seconds': elapsed, 'selection_seconds': load_seconds,
                      'foundation_load_count': self.load_count, 'torch_version': torch.__version__,
                      'initialization_warmup_seconds': self.warmup_seconds,
                      'gpu': torch.cuda.get_device_name(), 'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30,
                      'output': str(output), 'training_executed': False}
            if record['sample_rate'] != VOXCPM2_SAMPLE_RATE:
                raise ValueError('Unexpected model sample rate')
            write_sample(output, waveform, record, sf)
            return str(output), record


@dataclass(frozen=True)
class Generation:
    language: str
    text: str
    style: str
    style_instruction: str
    seed: int
    output: Path
    id: str | None = None


def make_generation(
    *,
    language: str,
    text: str,
    style: str,
    seed: int,
    output: Path,
    sample_id: str | None = None,
    style_instruction: str | None = None,
) -> Generation:
    if language not in LANGUAGES:
        raise ValueError("language must be ja or id")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be nonempty")
    if not isinstance(style, str) or style not in STYLES:
        raise ValueError(f"unknown style preset: {style}")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 through 4294967295")
    if output.suffix.lower() != ".wav":
        raise ValueError("output must end in .wav")
    if style_instruction is None:
        style_instruction = STYLES[style]
    if not isinstance(style_instruction, str) or any(mark in style_instruction for mark in "()"):
        raise ValueError("style_instruction must be text without parentheses")
    return Generation(language, text.strip(), style, style_instruction.strip(), seed, output, sample_id)


def read_batch(args: argparse.Namespace) -> list[Generation]:
    requests = []
    seen = set()
    from yuuka.runtime import resolve_config_path
    with resolve_config_path(args.batch).open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                sample_id = row.get("id")
                if not isinstance(sample_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sample_id):
                    raise ValueError("id must contain letters, digits, hyphens, or underscores")
                language = row.get("language")
                seed = row.get("seed", args.seed)
                request = make_generation(
                    language=language,
                    text=row.get("text"),
                    style=row.get("style", args.style),
                    style_instruction=row.get("style_instruction", args.style_instruction),
                    seed=seed,
                    output=args.output / f"{language}_{sample_id}_seed_{seed}.wav"
                    if "seed" in row else args.output / f"{language}_{sample_id}.wav",
                    sample_id=sample_id,
                )
                output_key = request.output.name.casefold()
                if output_key in seen:
                    raise ValueError(f"duplicate output file: {request.output.name}")
                seen.add(output_key)
                requests.append(request)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{args.batch}:{line_number}: {exc}") from exc
    if not requests:
        raise ValueError(f"No generation requests in {args.batch}")
    return requests


def check_output_paths(requests: list[Generation]) -> None:
    for request in requests:
        for path in (request.output, request.output.with_suffix(".json")):
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")


def write_sample(path: Path, waveform, record: dict, soundfile) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(".json")
    created = []
    try:
        with path.open("xb") as wav:
            created.append(path)
            soundfile.write(wav, waveform, VOXCPM2_SAMPLE_RATE, format="WAV", subtype="PCM_16")
        with sidecar.open("x", encoding="utf-8") as metadata:
            created.append(sidecar)
            json.dump(record, metadata, indent=2, ensure_ascii=False)
            metadata.write("\n")
    except BaseException:
        for item in created:
            item.unlink(missing_ok=True)
        raise


def execute(args: argparse.Namespace, requests: list[Generation], settings: dict) -> None:
    check_output_paths(requests)
    check_local_model(args.model_dir)
    if args.reference_wav and not args.reference_wav.is_file():
        raise ValueError(f"Reference WAV is missing: {args.reference_wav}")
    adapter_config, adapter_weights = None, None
    if args.lora_dir:
        adapter_config = json_object(args.lora_dir / "lora_config.json").get("lora_config")
        if not isinstance(adapter_config, dict) or not adapter_config:
            raise ValueError("LoRA checkpoint must contain lora_config in lora_config.json")
        for name in ("lora_weights.safetensors", "lora_weights.ckpt"):
            path = args.lora_dir / name
            if path.is_file():
                adapter_weights = path
                break
        if adapter_weights is None:
            raise ValueError(f"LoRA weights are missing: {args.lora_dir}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    check_voxcpm_version()

    import numpy
    import soundfile
    import torch
    from voxcpm import VoxCPM
    from voxcpm.model.voxcpm2 import LoRAConfig

    check_cuda_device(torch, args.gpu_index)
    reference_wav = str(args.reference_wav.resolve()) if args.reference_wav else None
    model = VoxCPM(
        voxcpm_model_path=str(args.model_dir.resolve()),
        enable_denoiser=False,
        optimize=False,
        device=f"cuda:{args.gpu_index}",
        lora_config=LoRAConfig(**adapter_config) if adapter_config else None,
    )
    if adapter_weights:
        loaded, skipped = model.load_lora(str(adapter_weights))
        if not loaded or skipped:
            raise ValueError(f"Incompatible LoRA weights: {len(loaded)} loaded and {len(skipped)} skipped")
    if model.tts_model.sample_rate != VOXCPM2_SAMPLE_RATE:
        raise ValueError(f"Expected 48 kHz from VoxCPM2, got {model.tts_model.sample_rate}")
    details = {
        "model_version": args.model_version,
        "model_directory": str(args.model_dir),
        "model_config_sha256": sha256_file(args.model_dir / "config.json"),
        "voxcpm_version": VOXCPM_VERSION,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(args.gpu_index),
        "device": f"cuda:{args.gpu_index}",
        "adaptation": str(args.lora_dir) if args.lora_dir else None,
        "lora_weights_sha256": sha256_file(adapter_weights) if adapter_weights else None,
        "voice_profile": args.voice_profile or "none",
        "reference_audio": str(args.reference_wav) if args.reference_wav else None,
        "reference_sha256": sha256_file(args.reference_wav) if args.reference_wav else None,
        "sample_rate": VOXCPM2_SAMPLE_RATE,
        "settings": settings,
    }
    for request in requests:
        random.seed(request.seed)
        numpy.random.seed(request.seed)
        torch.manual_seed(request.seed)
        target = request.text
        if request.style_instruction:
            target = f"({request.style_instruction}){target}"
        with torch.inference_mode():
            waveform = model.generate(text=target, reference_wav_path=reference_wav, **settings)
        if waveform.ndim != 1 or waveform.size == 0 or not numpy.isfinite(waveform).all():
            raise ValueError(f"VoxCPM2 generated invalid audio for {request.output}")
        record = {**details, **asdict(request), "output": str(request.output), "model_input": target}
        write_sample(request.output, waveform, record, soundfile)
        print(request.output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--batch", type=Path, help="UTF-8 JSONL rows with id, language, text, and optional style or seed")
    parser.add_argument("--language", choices=LANGUAGES)
    parser.add_argument("--style", choices=STYLES, default="neutral")
    parser.add_argument("--style-instruction", help="English control instruction overriding the preset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="Single WAV path or batch output directory")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--lora-dir", type=Path)
    parser.add_argument("--reference-wav", type=Path)
    parser.add_argument("--voice-profile", help="Reference profile identifier, for example yuuka_original, vits_a0 or vits_a1")
    parser.add_argument("--gpu-index", type=int, default=0, help="Torch-visible CUDA device index")
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument("--execute", action="store_true", help="Generate WAVs on the selected GPU")
    args = parser.parse_args()
    try:
        if not args.model_version.strip():
            raise ValueError("--model-version must contain a model identifier")
        if bool(args.reference_wav) != bool(args.voice_profile):
            raise ValueError("--reference-wav and --voice-profile are used together")
        if args.reference_wav and args.reference_wav.suffix.lower() != ".wav":
            raise ValueError("--reference-wav must end in .wav")
        if args.batch and args.language:
            raise ValueError("Batch mode reads language from each row")
        if (
            args.gpu_index < 0
            or not math.isfinite(args.cfg_value)
            or args.cfg_value <= 0
            or args.inference_timesteps < 1
            or args.max_len <= 2
        ):
            raise ValueError("Generation settings are outside their supported range")
        requests = read_batch(args) if args.batch else [make_generation(
            language=args.language,
            text=args.text,
            style=args.style,
            style_instruction=args.style_instruction,
            seed=args.seed,
            output=args.output,
        )]
        settings = {
            "cfg_value": args.cfg_value,
            "inference_timesteps": args.inference_timesteps,
            "min_len": 2,
            "max_len": args.max_len,
            "normalize": False,
            "denoise": False,
            "retry_badcase": True,
            "retry_badcase_max_times": 3,
            "retry_badcase_ratio_threshold": 6.0,
        }
        if args.execute:
            execute(args, requests, settings)
        else:
            print(json.dumps({
                "status": "preview",
                "model_version": args.model_version,
                "model_directory": str(args.model_dir),
                "lora_directory": str(args.lora_dir) if args.lora_dir else None,
                "voice_profile": args.voice_profile or "none",
                "reference_audio": str(args.reference_wav) if args.reference_wav else None,
                "settings": settings,
                "requests": [{**asdict(request), "output": str(request.output)} for request in requests],
            }, indent=2))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0
