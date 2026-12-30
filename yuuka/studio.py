"""Yuuka TTS Studio: local, queued Gradio inference with a single cached foundation."""
import argparse
import os
from pathlib import Path

from yuuka.models import load_registry, resolve
from yuuka.inference import InferenceSession
from yuuka.runtime import PROJECT_ROOT


def default_model_id(session):
    candidate = session.registry.get('defaults', {}).get('model_id')
    if candidate in session.entries:
        weights = session.entries[candidate].get('weights')
        if weights is None or resolve(weights).is_file():
            return candidate
    return 'foundation'


def family_checkpoints(session, family):
    entries = [entry for entry in session.entries.values() if entry['family'] == family]
    entries.sort(key=lambda entry: entry['update'] or 0)
    selected = next((entry['id'] for entry in entries if entry.get('preferred')), entries[-1]['id'])
    return [(entry['label'], entry['id']) for entry in entries], selected


def build_app(session):
    import gradio as gr
    families = list(dict.fromkeys(entry['family'] for entry in session.entries.values()))
    references = list(session.references)
    initial_id = default_model_id(session)
    initial_family = session.entries[initial_id]['family']
    initial_choices, _ = family_checkpoints(session, initial_family)

    def choices(family):
        options, selected = family_checkpoints(session, family)
        return gr.Dropdown(choices=options, value=selected)

    def generate(text, language, checkpoint, reference, cfg, steps, seed):
        path, metadata = session.generate(text, language, checkpoint, reference, cfg, steps, seed)
        status = (f"{checkpoint} · {metadata['duration_seconds']:.2f}s audio · "
                  f"{metadata['generation_seconds']:.2f}s generation · seed {metadata['seed']}")
        return path, path, str(Path(path).with_suffix('.json')), status, metadata

    with gr.Blocks(title='Yuuka TTS Studio', analytics_enabled=False) as app:
        gr.Markdown('# Yuuka TTS Studio\nJapanese and Indonesian speech, generated locally with Yuuka references.')
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label='Text', lines=5, placeholder='Enter Japanese or Indonesian text…',
                                  value='先生、一緒に計算を確認しましょう。')
                language = gr.Radio([('Japanese', 'ja'), ('Indonesian', 'id')], value='ja', label='Language')
                with gr.Row():
                    family = gr.Dropdown(families, value=initial_family, label='Model')
                    checkpoint = gr.Dropdown(initial_choices, value=initial_id, label='Checkpoint')
                reference = gr.Dropdown(references, value=references[0], label='Yuuka reference')
                preview = gr.Audio(value=str(resolve(session.references[references[0]]['path'])),
                                   label='Reference preview', interactive=False, type='filepath', buttons=['download'])
                with gr.Row():
                    cfg = gr.Slider(0.1, 5.0, value=2.0, step=0.1, label='CFG')
                    steps = gr.Slider(1, 50, value=10, step=1, label='Diffusion steps')
                    seed = gr.Number(value=42, precision=0, minimum=0, maximum=2**32-1, label='Seed')
                button = gr.Button('Generate speech', variant='primary')
                gr.Markdown('Denoising and text normalization are off. For long passages, generate one paragraph at a time.')
            with gr.Column(scale=2):
                result = gr.Audio(label='Generated speech', type='filepath', format='wav', interactive=False,
                                  buttons=['download'])
                status = gr.Textbox(label='Result', interactive=False)
                download = gr.File(label='Download WAV', interactive=False, height=90)
                metadata_file = gr.File(label='Download generation metadata', interactive=False, height=90)
                with gr.Accordion('Generation details', open=False):
                    metadata = gr.JSON(label='Metadata')
        family.change(choices, family, checkpoint, queue=False, api_name=False)
        reference.change(lambda key: str(resolve(session.references[key]['path'])), reference, preview,
                         queue=False, api_name=False)
        button.click(generate, [text, language, checkpoint, reference, cfg, steps, seed],
                     [result, download, metadata_file, status, metadata],
                     concurrency_limit=1, concurrency_id='gpu', api_name='generate')
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--registry', type=Path, default=PROJECT_ROOT / 'configs/models.json')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'experiments/studio')
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', GRADIO_ANALYTICS_ENABLED='False')
    os.environ['GRADIO_TEMP_DIR'] = str(PROJECT_ROOT / 'experiments/studio-cache')
    import torch
    torch.set_num_threads(6)
    session = InferenceSession(load_registry(args.registry), args.output)
    session.select(default_model_id(session))
    app = build_app(session)
    app.queue(default_concurrency_limit=1, max_size=16).launch(
        server_name='127.0.0.1', server_port=args.port, share=False, show_error=True,
        allowed_paths=[str(session.output_dir)] + [str(resolve(ref['path'])) for ref in session.references.values()],
        blocked_paths=[str(PROJECT_ROOT / name) for name in ('models', '.git', '.venv', 'external')])


if __name__ == '__main__':
    main()
