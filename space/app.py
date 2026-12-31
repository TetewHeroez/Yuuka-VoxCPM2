"""Entry point for the private Gradio ZeroGPU Space."""
import os
import tempfile
from pathlib import Path

os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'

import spaces  # Initialize ZeroGPU before importing torch or Gradio.
from huggingface_hub import snapshot_download

from yuuka.inference import InferenceSession
from yuuka.models import load_registry, resolve
from yuuka.runtime import PROJECT_ROOT, check_voxcpm_version
from yuuka.studio import build_app, english_ui


def create_studio():
    check_voxcpm_version()
    registry = load_registry()
    base = registry['foundation']
    snapshot = Path(snapshot_download(
        repo_id='openbmb/VoxCPM2', revision=base['revision'],
        allow_patterns=list(base['files']), token=False,
    ))
    base['path'] = str(snapshot)
    base['files'] = {str(snapshot / name): digest for name, digest in base['files'].items()}
    session = InferenceSession(registry, tempfile.mkdtemp(prefix='yuuka-output-'))
    session.preload(registry['defaults']['model_id'])
    demo = build_app(session, gpu=spaces.GPU(duration=60))
    demo.queue(default_concurrency_limit=1, max_size=4).launch(
        **english_ui(),
        share=False,
        allowed_paths=[str(session.output_dir)] + [str(resolve(r['path'])) for r in session.references.values()],
        blocked_paths=[str(PROJECT_ROOT / d) for d in ('adapter', '.git', 'configs')] + [str(snapshot)],
    )


if __name__ == '__main__':
    create_studio()
