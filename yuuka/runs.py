"""Read run artifacts without loading models or changing historical records."""
from pathlib import Path
import hashlib
import json
import math


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as source:
        return [json.loads(line) for line in source if line.strip()]


def write_json(path, value):
    """Create a new artifact; never replace an existing receipt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as target:
        json.dump(value, target, ensure_ascii=False, indent=2, allow_nan=False)
        target.write('\n')


def sha256(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def load_metrics(run_dir):
    """Normalize update numbering for old and instrumented JSONL logs."""
    result = []
    seen = set()
    for raw in read_jsonl(Path(run_dir) / 'metrics.jsonl'):
        row = dict(raw)
        row['update'] = row.get('update', row['step'] + 1)
        key = row['split'], row['step']
        if key in seen or row['update'] != row['step'] + 1:
            raise ValueError('Duplicate metric or inconsistent step/update numbering')
        if not all(math.isfinite(v) for v in row['metrics'].values()):
            raise ValueError('Nonfinite metric')
        seen.add(key)
        result.append(row)
    return result


def load_run(run_dir):
    """Support both the public launcher and archived experiment receipt layouts."""
    directory = Path(run_dir).resolve()
    receipt = read_json(directory / 'run.json')
    config = receipt['config']
    if isinstance(config, str):
        import yaml
        config = yaml.safe_load((directory / config).read_text(encoding='utf-8-sig'))
    result = {'directory': directory, 'receipt': receipt, 'config': config}
    if (directory / 'metrics.jsonl').exists():
        result['metrics'] = load_metrics(directory)
    for name in ['completion', 'peak-vram', 'execution-result']:
        if (directory / (name + '.json')).exists():
            result[name] = read_json(directory / (name + '.json'))
    return result


def verify_manifest_hashes(run_dir):
    directory = Path(run_dir)
    receipt = read_json(directory / 'run.json')
    expected = receipt.get('manifest_sha256', {})
    for split, digest in expected.items():
        if sha256(directory / (split + '.jsonl')) != digest:
            raise ValueError(f'Manifest changed: {split}')
    return expected
