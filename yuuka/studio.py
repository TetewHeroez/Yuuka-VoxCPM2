"""Yuuka TTS Studio runs queued Gradio inference with a shared foundation model."""
import argparse
import os
import re
from pathlib import Path

from yuuka.models import load_registry, resolve
from yuuka.inference import InferenceSession
from yuuka.prosody import (
    INTONATION_OPTIONS,
    PACE_OPTIONS,
    compose_style_instruction,
    infer_auto_prosody,
)
from yuuka.runtime import PROJECT_ROOT

MODE_LABELS = [
    ('Controllable Cloning (Yuuka + style control)', 'controllable_cloning'),
    ('Ultimate Cloning (max detail via ref transcript)', 'ultimate_cloning'),
    ('Voice Design (no reference audio)', 'voice_design'),
]

STYLE_LABELS = [
    ('Auto (detect from text)', 'auto'),
    ('Neutral (no style prompt)', 'neutral'),
    ('Calm explanatory', 'calm_explanatory'),
    ('Lecture / clear teacher', 'lecture_clear'),
    ('Serious', 'serious'),
    ('Confident', 'confident'),
    ('Gentle / warm', 'gentle_warm'),
    ('Cheerful', 'cheerful'),
    ('Curious', 'curious'),
    ('Playful', 'playful'),
    ('Surprised', 'surprised'),
    ('Embarrassed', 'embarrassed'),
    ('Tsundere', 'tsundere'),
    ('Strict / scolding', 'strict_scolding'),
    ('Pouting', 'pouting'),
    ('Worried', 'worried'),
    ('Excited', 'excited'),
    ('Tired / sleepy', 'tired_sleepy'),
    ('Whisper / ASMR', 'whisper_asmr'),
]

PACE_LABELS = [
    ('Auto / preset default', 'auto'),
    ('Very slow', 'very_slow'),
    ('Slow', 'slow'),
    ('Normal', 'normal'),
    ('Fast', 'fast'),
    ('Very fast', 'very_fast'),
]

INTONATION_LABELS = [
    ('Auto / preset default', 'auto'),
    ('Flat / calm', 'flat_calm'),
    ('Natural', 'natural'),
    ('Rising question', 'rising_question'),
    ('Expressive', 'expressive'),
    ('Emphatic', 'emphatic'),
    ('Soft / intimate', 'soft_intimate'),
]


class EnglishControls:
    """Keep Gradio's English fallback for controls that cache their labels on mount."""

    def __init__(self, app):
        import gradio as gr

        self.app = app
        assets = Path(gr.__file__).parent / 'templates' / 'frontend' / 'assets'
        # Only intercept language packs explicitly listed by the pinned Gradio frontend.
        self.packs = set()
        for bundle in assets.glob('i18n-*.js'):
            self.packs.update(re.findall(
                r'"\./lang/[^"]+\.json"[^,]+?import\("\./([^"/]+\.js)"\)',
                bundle.read_text(encoding='utf-8')))
        if not self.packs:
            raise RuntimeError('Cannot locate language packs in the installed Gradio version.')

    async def __call__(self, scope, receive, send):
        _, assets, name = scope.get('path', '').rpartition('/assets/')
        if scope['type'] == 'http' and scope['method'] == 'GET' and assets and name in self.packs:
            from starlette.responses import Response
            # Gradio resolves missing translation keys from its built-in English dictionary.
            response = Response('export default {};', media_type='text/javascript',
                                headers={'Cache-Control': 'no-store'})
            return await response(scope, receive, send)
        return await self.app(scope, receive, send)


def english_ui():
    """Use the same client-side locale handling on desktop and Spaces."""
    from starlette.middleware import Middleware

    # Language packs load asynchronously. Keep the document language correct for screen readers.
    return dict(ssr_mode=False, app_kwargs={'middleware': [Middleware(EnglishControls)]}, js="""
        (() => {
            const root = document.documentElement;
            const syncLanguage = () => {
                if (root.lang !== "en") root.lang = "en";
            };
            new MutationObserver(syncLanguage).observe(root, {attributeFilter: ["lang"]});
            syncLanguage();
        })();
    """)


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


def build_app(session, *, gpu=None):
    import gradio as gr
    families = list(dict.fromkeys(entry['family'] for entry in session.entries.values()))
    references = list(session.references)
    initial_id = default_model_id(session)
    initial_family = session.entries[initial_id]['family']
    initial_choices, _ = family_checkpoints(session, initial_family)
    initial_ref = references[0] if references else None
    initial_ref_path = str(resolve(session.references[initial_ref]['path'])) if initial_ref else None
    initial_ref_text = session.references[initial_ref].get('text', '') if initial_ref else ''

    def choices(family):
        options, selected = family_checkpoints(session, family)
        return gr.Dropdown(choices=options, value=selected)

    def preview_style(text_value, lang, style_value, pace_value, int_value):
        if style_value == 'auto' and not (text_value or '').strip():
            return ''
        composed = compose_style_instruction(
            text_value if (text_value or '').strip() else 'preview',
            language=lang,
            style=style_value,
            pace=pace_value,
            intonation=int_value,
        )
        return composed['style_instruction']

    def apply_auto(text_value, lang):
        inferred = infer_auto_prosody(text_value, language=lang)
        composed = compose_style_instruction(
            text_value if (text_value or '').strip() else 'preview',
            language=lang,
            style=inferred['style'],
            pace=inferred['pace'],
            intonation=inferred['intonation'],
        )
        return inferred['style'], inferred['pace'], inferred['intonation'], composed['style_instruction']

    def on_reference_change(key):
        if not key or key not in session.references:
            return None, ''
        ref = session.references[key]
        return str(resolve(ref['path'])), ref.get('text', '')

    def on_mode_change(selected_mode):
        show_ref = selected_mode != 'voice_design'
        show_prompt = selected_mode == 'ultimate_cloning'
        show_style = selected_mode != 'ultimate_cloning'
        return (
            gr.update(visible=show_ref),
            gr.update(visible=show_prompt),
            gr.update(visible=show_style),
        )

    def generate(text_value, lang, checkpoint_id, ref_key, custom_ref, ref_transcript,
                 selected_mode, style_value, pace_value, int_value, instruction_text,
                 cfg_value, step_count, seed_value, do_normalize, max_frames):
        effective_instruction = instruction_text
        if selected_mode == 'controllable_cloning' and style_value == 'auto' and not (instruction_text or '').strip():
            effective_instruction = None
        elif selected_mode == 'voice_design' and style_value == 'auto' and not (instruction_text or '').strip():
            effective_instruction = None
        path, metadata = session.generate(
            text_value,
            lang,
            checkpoint_id,
            reference_id=ref_key,
            cfg=cfg_value,
            steps=step_count,
            seed=seed_value,
            style=style_value,
            style_instruction=effective_instruction,
            pace=pace_value,
            intonation=int_value,
            mode=selected_mode,
            custom_reference_path=custom_ref,
            prompt_text=ref_transcript,
            normalize=do_normalize,
            max_len=max_frames,
        )
        status = (
            f"{checkpoint_id} · {metadata['mode']} · {metadata['style']}"
            f" (pace={metadata['pace']}, intonation={metadata['intonation']}) · "
            f"{metadata['duration_seconds']:.2f}s audio · "
            f"{metadata['generation_seconds']:.2f}s gen · seed {metadata['seed']}"
        )
        return path, path, str(Path(path).with_suffix('.json')), status, metadata

    with gr.Blocks(title='Yuuka TTS Studio', analytics_enabled=False) as app:
        subtitle = ('Private ZeroGPU Space. Select Generate speech to request a GPU. '
                    'Download results before the Space restarts.' if gpu else
                    'Japanese and Indonesian speech, generated locally with VoxCPM2.')
        gr.Markdown(f'# Yuuka TTS Studio\n{subtitle}')
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label='Text', lines=5, placeholder='Enter Japanese or Indonesian text...',
                                  value='先生、一緒に計算を確認しましょう。')
                language = gr.Radio([('Japanese', 'ja'), ('Indonesian', 'id')], value='ja', label='Language')
                with gr.Row():
                    family = gr.Dropdown(families, value=initial_family, label='Model')
                    checkpoint = gr.Dropdown(initial_choices, value=initial_id, label='Checkpoint')
                mode = gr.Radio(MODE_LABELS, value='controllable_cloning', label='Generation mode')
                with gr.Group(visible=True) as ref_group:
                    if not references:
                        gr.Markdown('Upload a reference for cloning, or choose Voice Design and enter a voice description.')
                    with gr.Row():
                        reference = gr.Dropdown(references, value=initial_ref, label='Built-in Yuuka reference',
                                                visible=bool(references))
                        custom_reference = gr.Audio(
                            label='Custom reference audio (optional upload)',
                            type='filepath',
                            sources=['upload'],
                        )
                    preview = gr.Audio(
                        value=initial_ref_path,
                        label='Built-in reference preview',
                        visible=bool(references),
                        interactive=False,
                        type='filepath',
                        buttons=['download'],
                    )
                prompt_text = gr.Textbox(
                    label='Reference transcript (required for Ultimate Cloning)',
                    value=initial_ref_text,
                    placeholder='Exact transcript of the selected or uploaded reference audio',
                    lines=2,
                    visible=False,
                )
                with gr.Group(visible=True) as style_group:
                    with gr.Row():
                        style = gr.Dropdown(STYLE_LABELS, value='neutral', label='Style preset')
                        pace = gr.Dropdown(PACE_LABELS, value='auto', label='Speaking pace')
                        intonation = gr.Dropdown(INTONATION_LABELS, value='auto', label='Intonation / energy')
                    with gr.Row():
                        style_instruction = gr.Textbox(
                            label='Style / voice instruction (English, editable)',
                            value='',
                            placeholder='Blank for neutral, auto-filled by presets, or write your own (no parentheses)',
                            lines=1,
                            scale=4,
                        )
                        auto_btn = gr.Button('Auto from text', scale=1)
                with gr.Accordion('Advanced settings', open=False):
                    with gr.Row():
                        cfg = gr.Slider(0.1, 5.0, value=2.0, step=0.1, label='CFG')
                        steps = gr.Slider(1, 50, value=10, step=1, label='Diffusion steps')
                        seed = gr.Number(value=42, precision=0, minimum=0, maximum=2**32-1, label='Seed')
                    with gr.Row():
                        normalize = gr.Checkbox(value=False, label='Text normalization (numbers/dates)')
                        max_len = gr.Slider(128, 2048, value=512, step=64, label='Max length (frames)')
                button = gr.Button('Generate speech', variant='primary')
                gr.Markdown(
                    'Controllable Cloning and Voice Design send non-empty instructions as `(instruction)text`. '
                    'Ultimate Cloning ignores style controls and continues from the reference transcript.'
                )
            with gr.Column(scale=2):
                result = gr.Audio(label='Generated speech', type='filepath', format='wav', interactive=False,
                                  buttons=['download'])
                status = gr.Textbox(label='Result', interactive=False)
                download = gr.File(label='Download WAV', interactive=False, height=90)
                metadata_file = gr.File(label='Download generation metadata', interactive=False, height=90)
                with gr.Accordion('Generation details', open=False):
                    metadata = gr.JSON(label='Metadata')
        family.change(choices, family, checkpoint, queue=False, api_name=False)
        reference.change(on_reference_change, reference, [preview, prompt_text], queue=False, api_name=False)
        mode.change(on_mode_change, mode, [ref_group, prompt_text, style_group], queue=False, api_name=False)
        for control in (style, pace, intonation):
            control.change(preview_style, [text, language, style, pace, intonation],
                           style_instruction, queue=False, api_name=False)
        auto_btn.click(apply_auto, [text, language], [style, pace, intonation, style_instruction],
                       queue=False, api_name=False)
        button.click(
            gpu(generate) if gpu else generate,
            [text, language, checkpoint, reference, custom_reference, prompt_text,
             mode, style, pace, intonation, style_instruction,
             cfg, steps, seed, normalize, max_len],
            [result, download, metadata_file, status, metadata],
            concurrency_limit=1, concurrency_id='gpu', api_name='generate',
        )
    return app


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--share', action='store_true', help='Create a public Gradio link')
    parser.add_argument('--server-name', default='127.0.0.1', help='Address for the Gradio server')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--registry', type=Path, default=PROJECT_ROOT / 'configs/models.json')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'experiments/studio')
    return parser.parse_args(argv)


def main():
    args = parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', GRADIO_ANALYTICS_ENABLED='False')
    os.environ['GRADIO_TEMP_DIR'] = str(PROJECT_ROOT / 'experiments/studio-cache')
    import torch
    torch.set_num_threads(6)
    session = InferenceSession(load_registry(args.registry), args.output)
    session.select(default_model_id(session))
    app = build_app(session)
    app.queue(default_concurrency_limit=1, max_size=16).launch(
        **english_ui(),
        server_name=args.server_name, server_port=args.port, share=args.share, show_error=True,
        allowed_paths=[str(session.output_dir)] + [str(resolve(ref['path'])) for ref in session.references.values()],
        blocked_paths=[str(PROJECT_ROOT / name) for name in ('models', '.git', '.venv', 'external')])


if __name__ == '__main__':
    main()
