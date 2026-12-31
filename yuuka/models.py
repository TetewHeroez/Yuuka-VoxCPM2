"""Build an inference registry from a local experiment archive or portable assets."""
from pathlib import Path
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile
import argparse
import json
import warnings

from yuuka.runtime import PROJECT_ROOT, check_local_model
from yuuka.runs import read_json, write_json, sha256

DEFAULT_REGISTRY = PROJECT_ROOT / 'configs/models.json'
DEFAULT_FOUNDATION = PROJECT_ROOT / 'models/VoxCPM2'


def resolve(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def relative(path):
    return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()


def load_registry(path=None):
    registry = read_json(path or DEFAULT_REGISTRY)
    entries = registry['models']
    if len({entry['id'] for entry in entries}) != len(entries):
        raise ValueError('Duplicate model IDs in registry')
    if not any(entry['id'] == 'foundation' for entry in entries):
        raise ValueError('Registry must include the foundation')
    return registry


def _foundation_entry():
    return {'id': 'foundation', 'family': 'Foundation', 'label': 'VoxCPM2 foundation',
            'update': None, 'weights': None, 'lora_config': None, 'aliases': []}


def _adapter_tensor_count(weights, config):
    """Inspect paired LoRA matrices on CPU without loading the model or tensor data."""
    from safetensors import SafetensorError, safe_open

    rank = config.get('r')
    if type(rank) is not int or rank < 1:
        raise ValueError(f'{weights}: expected a positive integer LoRA rank (r)')
    try:
        with safe_open(str(weights), framework='pt', device='cpu') as tensors:
            shapes = {name: tensors.get_slice(name).get_shape() for name in tensors.keys()}
    except SafetensorError as exc:
        raise ValueError(f'Cannot read {weights}: {exc}') from exc
    if not shapes:
        raise ValueError(f'{weights}: empty adapter')
    for name, shape in shapes.items():
        layer, _, matrix = name.rpartition('.')
        if not layer or matrix not in ('lora_A', 'lora_B'):
            raise ValueError(f'{weights}: unexpected adapter key {name}')
        other = 'lora_B' if matrix == 'lora_A' else 'lora_A'
        if f'{layer}.{other}' not in shapes:
            raise ValueError(f'{weights}: missing {layer}.{other}')
        axis = 0 if matrix == 'lora_A' else 1
        if len(shape) != 2 or min(shape) <= 0 or shape[axis] != rank:
            raise ValueError(f'{weights}: invalid shape {shape} for {name} at rank {rank}')
    return len(shapes)


def _publish_registry(path, registry):
    """Replace the generated JSON only after a complete write on the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(registry, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def build_portable_registry(foundation_dir=DEFAULT_FOUNDATION, *, assets_dir, output_registry,
                            reference_metadata=DEFAULT_REGISTRY):
    """Index a standalone snapshot and read-only assets without training receipts."""
    foundation = Path(foundation_dir).resolve()
    assets = Path(assets_dir).resolve()
    output = Path(output_registry).resolve()
    metadata_path = Path(reference_metadata).resolve()
    if output in (DEFAULT_REGISTRY.resolve(), metadata_path) or any(
            output.is_relative_to(root) for root in (foundation, assets)):
        raise ValueError('Write the registry outside the model and asset folders, separate from input metadata')
    if not assets.is_dir():
        raise FileNotFoundError(f'Assets directory not found: {assets}')
    check_local_model(foundation)
    metadata = read_json(metadata_path)
    transcripts = {ref['sha256']: ref['text'] for ref in metadata.get('references', []) if ref.get('text')}
    known = {m['sha256']: m for m in metadata.get('models', []) if m.get('sha256')}
    preferred_id = metadata.get('defaults', {}).get('model_id')
    files = {str(p): sha256(p) for p in sorted(foundation.rglob('*'))
             if p.is_file() and not {'.cache', '__pycache__'}.intersection(p.relative_to(foundation).parts)}
    models = [_foundation_entry()]
    references = []
    for path in sorted(assets.rglob('*')):
        if path.is_symlink() or not path.is_file():
            continue
        if path.suffix.lower() == '.wav':
            digest = sha256(path)
            references.append({'id': path.relative_to(assets).as_posix(),
                               'path': str(path), 'sha256': digest, 'text': transcripts.get(digest, '')})
        elif path.name == 'lora_weights.safetensors':
            config_path = path.with_name('lora_config.json')
            if not config_path.is_file():
                warnings.warn(f'Skipping {path}: missing {config_path.name}', stacklevel=2)
                continue
            try:
                settings = read_json(config_path)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{config_path}: {exc}') from exc
            config = settings.get('lora_config') if isinstance(settings, dict) else None
            if not isinstance(config, dict) or not config:
                raise ValueError(f'{config_path}: missing lora_config object')
            count = _adapter_tensor_count(path, config)
            digest = sha256(path)
            match = known.get(digest, {})
            label = path.parent.relative_to(assets).as_posix() if path.parent != assets else assets.name
            if match.get('family') and match.get('update') is not None:
                label = f"{match['family']} / Update {match['update']} ({label})"
            models.append({'id': f'lora-{len(models)}', 'family': 'LoRA', 'label': label,
                           'update': match.get('update'), 'weights': str(path), 'sha256': digest,
                           'bytes': path.stat().st_size, 'lora_config': config, 'tensor_count': count,
                           'preferred': bool(preferred_id and match.get('id') == preferred_id)})
    selected = models[0]
    if len(models) > 1:
        selected = next((m for m in models[1:] if m['preferred']), models[1])
        selected['preferred'] = True
    registry = {'schema_version': 1, 'foundation': {'path': str(foundation), 'files': files},
                'models': models, 'references': references,
                'defaults': {'model_id': selected['id'], 'cfg_value': 2.0, 'inference_timesteps': 10,
                             'seed': 42, 'normalize': False, 'denoise': False}}
    _publish_registry(output, registry)
    return registry


def inspect_models(output, registry_path):
    """Inventory original files; write NEW receipts and registry, never copy weights."""
    import torch
    from safetensors import safe_open

    output, registry_path = Path(output), Path(registry_path)
    if output.exists() or registry_path.exists():
        raise FileExistsError('Choose unused inventory and registry paths')
    foundation = DEFAULT_FOUNDATION
    foundation_files = []
    for path in sorted(foundation.rglob('*')):
        if path.is_file() and '.cache' not in path.parts:
            foundation_files.append({'path': str(path), 'bytes': path.stat().st_size,
                                     'format': path.suffix, 'sha256': sha256(path)})
    models = [_foundation_entry()]
    names = {'lora-main-20261211': ('main', 'LoRA 100 / 41 clips', 100),
             'lora-auto-expanded-20261212': ('expanded', 'LoRA 300 / 542 clips', 300),
             'lora-maximum-20261212': ('maximum', 'LoRA Maximum / 837 pairs', 950),
             'lora-reviewed-20261211': ('pilot', 'Historical pilot', 4)}
    checkpoints, failures, unique = [], [], {}
    # Search all experiment paths, not just the four known run directories.
    paths = sorted({p for pattern in ('lora_weights.safetensors', 'lora_weights.ckpt', 'lora_weights.pth')
                    for root in (PROJECT_ROOT / 'experiments', PROJECT_ROOT / 'models')
                    for p in root.rglob(pattern)})
    for weights in paths:
        directory = weights.parent
        run = directory.parent.parent.name
        record = {'directory': str(directory), 'run_id': run, 'files': []}
        for p in sorted(directory.iterdir()):
            if p.is_file():
                record['files'].append({'path': str(p), 'bytes': p.stat().st_size,
                                        'format': p.suffix, 'sha256': sha256(p)})
        try:
            config = read_json(directory / 'lora_config.json')['lora_config']
            state = read_json(directory / 'training_state.json')
            scheduler_path = directory / 'scheduler.pth'
            update = (torch.load(scheduler_path, weights_only=True, map_location='cpu')['last_epoch']
                      if scheduler_path.exists() else None)
            digest = sha256(weights)
            if weights.suffix == '.safetensors':
                with safe_open(str(weights), framework='pt', device='cpu') as tensors:
                    shapes = {key: tensors.get_slice(key).get_shape() for key in tensors.keys()}
            else:
                tensors = torch.load(weights, weights_only=True, map_location='cpu')
                tensors = tensors.get('state_dict', tensors)
                shapes = {key: list(value.shape) for key, value in tensors.items()}
            if not shapes or not all('lora_' in key for key in shapes):
                raise ValueError('Expected nonempty adapter-only state dict')
            record.update(update=update, training_state=state, lora_config=config,
                          tensor_shapes=shapes, weights_sha256=digest,
                          compatibility='Readable; runtime verification pending')
            prefix, family, preferred = names.get(run, (run, run, None))
            key = (run, digest, json.dumps(config, sort_keys=True))
            if key not in unique:
                entry = {'id': f'{prefix}-{update if update is not None else directory.name}',
                         'family': family, 'label': f'Update {update} ({directory.name})',
                         'run_id': run, 'update': update, 'weights': relative(weights),
                         'sha256': digest, 'bytes': weights.stat().st_size,
                         'lora_config': config, 'tensor_count': len(shapes),
                         'preferred': update == preferred, 'aliases': []}
                unique[key] = entry
                models.append(entry)
            unique[key]['aliases'].append(relative(directory))
            # Prefer a numbered immutable checkpoint to a mutable-looking "latest" alias.
            if Path(unique[key]['weights']).parent.name == 'latest' and directory.name != 'latest':
                unique[key]['weights'] = relative(weights)
                unique[key]['label'] = f'Update {update} ({directory.name})'
            record['registry_id'] = unique[key]['id']
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
            failures.append(record)
        checkpoints.append(record)
    evidence = PROJECT_ROOT / 'experiments/voxcpm2/zero-shot-readiness-20261211'
    results = read_json(evidence / 'lora-maximum-evaluation-20261212/results.json')
    references = []
    for row in {row['reference_id']: row for row in results}.values():
        path = evidence / row['reference_wav_path']
        digest = sha256(path)
        if digest != row['reference_sha256']:
            raise ValueError(f'Reference changed: {path}')
        references.append({'id': row['reference_id'], 'path': relative(path), 'sha256': digest})
    default_id = 'maximum-950' if any(entry['id'] == 'maximum-950' for entry in models) else 'foundation'
    registry = {'schema_version': 1, 'foundation': {'path': relative(foundation),
                'files': {relative(Path(f['path'])): f['sha256'] for f in foundation_files}},
                'models': models, 'references': references,
                'defaults': {'model_id': default_id, 'cfg_value': 2.0, 'inference_timesteps': 10,
                             'seed': 42, 'normalize': False, 'denoise': False}}
    inventory = {'created_at': datetime.now(timezone.utc).isoformat(), 'foundation': foundation_files,
                 'checkpoints': checkpoints, 'failures': failures, 'registry': str(registry_path.resolve()),
                 'unique_adapters': len(models) - 1, 'checkpoint_directories': len(checkpoints),
                 'notes': ['Update numbers use scheduler.last_epoch (completed optimizer updates).',
                           'Optimizer/scheduler files are training state, not required for inference.',
                           'No original files moved, copied, renamed, deleted, or overwritten.']}
    write_json(output / 'inventory.json', inventory)
    write_json(registry_path, registry)
    lines = ['# Yuuka model inventory', '', f'{len(checkpoints)} checkpoint directories; '
             f'{len(models)-1} unique adapters; {len(failures)} inspection failures.', '',
             'One shared foundation: `' + str(foundation) + '`.', '',
             'Exact absolute paths, byte sizes, SHA-256, tensor shapes, full LoRA configurations, '
             'and training-state files are recorded in [inventory.json](inventory.json).', '',
             'All adapters below are safetensors; compatibility is confirmed separately by inference verification.', '',
             '| Model | Completed updates | Adapter bytes | Weight path |', '|---|---:|---:|---|']
    for entry in models[1:]:
        lines.append(f"| {entry['family']} | {entry['update']} | {entry['bytes']} | `{resolve(entry['weights'])}` |")
    lines.extend(['', '## Foundation files', ''])
    lines.extend(f"- `{f['path']}`: {f['bytes']} bytes; {f['format']}; SHA-256 `{f['sha256']}`" for f in foundation_files)
    lines.extend(['', '## Inspection failures', '', json.dumps(failures, ensure_ascii=False, indent=2)])
    (output / 'inventory.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--output', type=Path, help='New inventory directory for archived runs')
    source.add_argument('--assets-dir', type=Path, help='Portable folder with optional adapters and WAVs')
    parser.add_argument('--registry', type=Path, help='New registry for archived runs')
    parser.add_argument('--foundation-dir', type=Path, default=DEFAULT_FOUNDATION)
    parser.add_argument('--output-registry', type=Path, help='Replaceable portable registry JSON')
    parser.add_argument('--reference-metadata', type=Path, default=DEFAULT_REGISTRY)
    args = parser.parse_args()
    if args.assets_dir:
        if not args.output_registry or args.registry:
            parser.error('Use --assets-dir with --output-registry')
        try:
            registry = build_portable_registry(args.foundation_dir, assets_dir=args.assets_dir,
                                               output_registry=args.output_registry,
                                               reference_metadata=args.reference_metadata)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"Registered {len(registry['models']) - 1} adapters and {len(registry['references'])} references. "
              f"Default: {registry['defaults']['model_id']}")
        return
    if not args.registry or args.output_registry:
        parser.error('Use --output with --registry')
    result = inspect_models(args.output, args.registry)
    print(json.dumps({k: result[k] for k in ('unique_adapters', 'checkpoint_directories', 'failures')}))


if __name__ == '__main__':
    main()
