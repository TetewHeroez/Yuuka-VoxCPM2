"""Matched inference verification using the same session as Yuuka TTS Studio."""
import argparse
import html
import json
import os
from pathlib import Path
from yuuka.inference import InferenceSession
from yuuka.models import load_registry
from yuuka.runs import write_json, sha256


def verify_registry(registry, output):
    import numpy as np
    import soundfile as sf
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    session = InferenceSession(registry, output / 'audio')
    prompts = {'ja': '先生、一緒に計算を確認しましょう。',
               'id': 'Mari kita periksa perhitungannya bersama.'}
    results, failures = [], []
    for entry in registry['models']:
        for language, text in prompts.items():
            try:
                path, record = session.generate(text, language, entry['id'], 'game_original', 2, 10, 42)
                audio, rate = sf.read(path)
                if rate != 48000 or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-5:
                    raise ValueError('Saved WAV failed decode/signal check')
                record.update(audio_sha256=sha256(path), decoded_frames=len(audio),
                              aliases=entry.get('aliases', []), status='passed')
                results.append(record)
                print(f"PASS {entry['id']} {language} {record['duration_seconds']:.2f}s", flush=True)
            except Exception as exc:
                record = {'model_id': entry['id'], 'language': language, 'status': 'failed',
                          'error': f'{type(exc).__name__}: {exc}'}
                failures.append(record)
                print(json.dumps(record), flush=True)
            with (output / 'progress.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    # A->B->foundation must recover the exact original deterministic waveform.
    foundation_recheck = {}
    try:
        path, record = session.generate(prompts['ja'], 'ja', 'foundation', 'game_original', 2, 10, 42)
        original = next(r for r in results if r['model_id'] == 'foundation' and r['language'] == 'ja')
        foundation_recheck = {'output': path, 'sha256': sha256(path),
                              'matches_initial_waveform': sha256(path) == original['audio_sha256']}
        if not foundation_recheck['matches_initial_waveform']:
            failures.append({'model_id': 'foundation-return', 'error': 'Waveform differs after adapter switching'})
    except Exception as exc:
        failures.append({'model_id': 'foundation-return', 'error': str(exc)})
    summary = {'passed_generations': len(results), 'failures': failures, 'results': results,
               'foundation_load_count': session.load_count, 'foundation_return': foundation_recheck,
               'subjective_quality': 'Not scored; technical verification only.', 'training_executed': False}
    write_json(output / 'verification.json', summary)
    cards = []
    for entry in registry['models']:
        rows = [r for r in results if r['model_id'] == entry['id']]
        cards.append('<section><h2>' + html.escape(entry['family'] + ' / ' + entry['label']) + '</h2>')
        for row in rows:
            relative = Path(row['output']).relative_to(output).as_posix()
            cards.append(f'<p>{html.escape(row["language"] + ": " + row["text"])}</p>'
                         f'<audio controls preload="metadata" src="{relative}"></audio> '
                         f'<a href="{relative}" download>WAV</a>')
        cards.append('</section>')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            '<title>Yuuka model verification</title><style>body{max-width:1000px;margin:40px auto;padding:20px;'
            'font:16px/1.6 system-ui;background:#111827;color:#edf2ff}section{background:#1f2937;'
            'padding:20px;margin:20px 0;border-radius:12px}audio{width:85%}a{color:#93c5fd}</style>'
            '<h1>Yuuka model verification</h1><p>Identical text, reference, seed 42, CFG 2 and 10 diffusion steps. '
            'No normalization or denoising. Technical checks do not establish voice quality.</p>'
            f'<p>{len(results)} passed generations; {len(failures)} failures.</p>' + ''.join(cards) + '</html>')
    (output / 'index.html').write_text(page, encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import torch
    torch.set_num_threads(6)
    result = verify_registry(load_registry(args.registry), args.output)
    print(json.dumps({k: result[k] for k in ('passed_generations', 'failures', 'foundation_load_count', 'foundation_return')}))
    return 1 if result['failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
