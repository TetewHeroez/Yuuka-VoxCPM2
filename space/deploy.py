"""Package the desktop Studio or publish it to a new private ZeroGPU Space."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from yuuka.models import load_registry, resolve

ZERO_GPU = 'zero-a10g'
REVISION = '7936080b41163874f38610f46f438e2c0757f9fd'
BASE_FILES = ('config.json', 'model.safetensors', 'audiovae.pth', 'tokenizer.json',
              'special_tokens_map.json', 'tokenizer_config.json')
MODULES = ('__init__', 'inference', 'models', 'prosody', 'runtime', 'runs', 'studio')
REFERENCES = ('game_original', 'game_pajamas', 'asmr_native_1', 'asmr_native_2', 'asmr_native_3')


def checked_bytes(path, expected):
    source = resolve(path)
    if not source.is_relative_to(ROOT / 'experiments'):
        raise ValueError(f'Unexpected asset path: {source}')
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f'Asset hash mismatch: {source}')
    return content


def package():
    """Use an explicit file list. Never upload the workspace, secrets or run history."""
    payload = {name: (HERE / name).read_bytes() for name in
               ('app.py', 'packages.txt', 'requirements.txt', 'README.md')}
    payload['LICENSE'] = (ROOT / 'LICENSE').read_bytes()
    for name in MODULES:
        path = f'yuuka/{name}.py'
        payload[path] = (ROOT / path).read_bytes()

    registry = load_registry()
    base = registry['foundation']
    hashes = {name: base['files'][f"models/VoxCPM2/{name}"] for name in BASE_FILES}
    registry['foundation'] = {'revision': REVISION, 'files': hashes}
    models = {m['id']: m for m in registry['models']}
    adapter = models['maximum-950']
    path = 'adapter/lora_weights.safetensors'
    payload[path] = checked_bytes(adapter['weights'], adapter['sha256'])
    adapter.update(weights=path, aliases=[], label='Maximum 950')
    registry['models'] = [models['foundation'], adapter]
    registry['defaults']['model_id'] = adapter['id']
    references = {r['id']: r for r in registry['references']}
    registry['references'] = [references[key] for key in REFERENCES]
    for ref in registry['references']:
        path = f"references/{ref['id']}.wav"
        payload[path] = checked_bytes(ref['path'], ref['sha256'])
        ref['path'] = path
    payload['configs/models.json'] = json.dumps(registry, ensure_ascii=False, indent=2).encode()
    return payload


def publish(api, owner, payload):
    from huggingface_hub import CommitOperationAdd

    if api.whoami()['name'] != owner:
        raise RuntimeError('Hugging Face account mismatch. No Space created.')
    repo = f'{owner}/Yuuka-TTS-Studio'
    # Do not accept an existing repository or fall back to paid hardware.
    url = api.create_repo(repo_id=repo, repo_type='space', private=True, space_sdk='gradio',
                          space_hardware=ZERO_GPU, exist_ok=False)
    info = api.space_info(repo)
    if info.id != repo or info.private is not True or getattr(info, 'protected', False):
        raise RuntimeError('Space privacy could not be verified. No assets uploaded.')
    runtime = api.get_space_runtime(repo)
    if (runtime.requested_hardware or runtime.hardware) != ZERO_GPU:
        raise RuntimeError('ZeroGPU is not confirmed. No assets uploaded.')
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=content)
                  for name, content in payload.items()]
    commit = api.create_commit(repo_id=repo, repo_type='space', operations=operations,
                               parent_commit=info.sha, commit_message='Set up private Yuuka TTS Studio')
    remote = api.space_info(repo, revision=commit.oid, files_metadata=True)
    files = {f.rfilename: f for f in remote.siblings}
    if remote.private is not True or getattr(remote, 'protected', False):
        raise RuntimeError('Check Space visibility immediately.')
    for name, content in payload.items():
        f = files[name]
        if f.size != len(content) or (f.lfs and f.lfs.sha256 != hashlib.sha256(content).hexdigest()):
            raise RuntimeError(f'Upload verification failed for {name}')
    print(f'Uploaded {len(payload)} files at {commit.oid}. Monitor the build at {url}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--output', type=Path, help='Write a new local package directory')
    action.add_argument('--publish', metavar='OWNER', help='Create a private Space on this personal account')
    args = parser.parse_args()
    payload = package()
    print(f'Validated {len(payload)} files, {sum(map(len, payload.values())):,} bytes.')
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, content in payload.items():
            path = args.output / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
    if args.publish:
        from huggingface_hub import HfApi, get_token

        token = get_token()
        if not token:
            parser.error('Sign in locally with hf auth login using a token that can create private Spaces.')
        publish(HfApi(endpoint='https://huggingface.co', token=token), args.publish, payload)


if __name__ == '__main__':
    main()
