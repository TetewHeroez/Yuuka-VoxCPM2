"""Build an offline training dashboard and exportable figures from saved run logs.

Never starts inference/training or overwrites an existing report directory.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import os
import platform
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'yuuka-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np

BLUE, ORANGE, GREEN = '#2563eb', '#ea580c', '#078568'
LABELS = {'game_original': 'Game original', 'game_pajamas': 'Game pajamas',
          'asmr_native_1': 'ASMR 1*', 'asmr_native_2': 'ASMR 2', 'asmr_native_3': 'ASMR 3'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def plot_loss_curves(run_dir, output_dir):
    """Export logged loss components from any instrumented run; no model is loaded."""
    from yuuka.runs import load_metrics
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    records = load_metrics(run_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
    for ax, component in zip(axes, ['diff', 'stop', 'total']):
        for split in ['train', 'val']:
            rows = [row for row in records if row['split'] == split]
            values = []
            for row in rows:
                metrics = row['metrics']
                prefix = 'mean/' if split == 'train' and 'mean/diff' in metrics else 'loss/'
                value = (metrics[prefix+'diff'] + metrics[prefix+'stop'] if component == 'total'
                         else metrics[prefix+component])
                values.append(value)
            ax.plot([row['update'] for row in rows], values, label=split, marker='.' if split == 'val' else None)
        ax.set(title=component.capitalize() + ' loss', xlabel='Completed optimizer update', ylabel='Loss')
        ax.legend()
    for suffix in ['png', 'svg', 'pdf']:
        fig.savefig(output_dir / ('loss-curves.' + suffix), dpi=180)
    plt.close(fig)
    write_csv(output_dir/'logged-metrics.csv', [{'update': r['update'], 'split': r['split'], **r['metrics']} for r in records])
    write_json(output_dir/'provenance.json', {'source': str((run_dir/'metrics.jsonl').resolve()),
               'sha256': digest(run_dir/'metrics.jsonl'), 'training_or_inference_executed': False,
               'train_mean_used_when_available': True})
    return output_dir / 'loss-curves.png'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--evaluation-dir', type=Path, help='Legacy main-run paired evaluation; omit for generic loss curves')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    if args.evaluation_dir is None:
        print(plot_loss_curves(args.run_dir, args.output_dir))
        return
    run, evaluation, out = (p.resolve() for p in (args.run_dir, args.evaluation_dir, args.output_dir))
    paths = [run/'metrics.jsonl', run/'run.json', run/'summary-final.json', run/'test.jsonl',
             evaluation/'heldout-test-loss.json', run/'peak-vram.json']
    receipt, summary, test, peak = (read_json(p) for p in [paths[1], paths[2], paths[4], paths[5]])
    records = [json.loads(line) for line in paths[0].read_text().splitlines() if line.strip()]
    train = [r for r in records if r['split'] == 'train']
    val = [r for r in records if r['split'] == 'val']
    assert train and val and all(np.isfinite(v) for r in records for v in r['metrics'].values())
    assert len({r['step'] for r in train}) == len(train)
    assert len({r['step'] for r in val}) == len(val)
    selected_step = summary['selection']['selected_log_step']
    assert selected_step == min(val, key=lambda r: r['metrics']['loss/total'])['step']
    paired = [r for r in summary['paired_diagnostics'] if r['adapter_label'] == 'selected']
    assert len({r['audio'] for r in paired}) == len(paired) == 100
    assert {r['language'] for r in paired} == {'ja', 'id'}
    observations = test['observations']
    test_ids = sorted({r['sample_index'] for r in observations})
    for condition in ['base', 'adapter']:
        values = [r['total'] for r in observations if r['condition'] == condition]
        assert len(values) == len(test_ids)*len(test['noise_seeds'])
        assert np.isclose(np.mean(values), test['mean_total_loss'][condition])
        for idx in test_ids:
            assert {r['seed'] for r in observations if r['condition'] == condition and r['sample_index'] == idx} == set(test['noise_seeds'])
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12,
        'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': .16, 'savefig.facecolor': 'white', 'svg.fonttype': 'none'})
    x = np.array([r['step']+1 for r in train])
    vx = np.array([r['step']+1 for r in val])
    weights = receipt['config']['lambdas']
    total_train = [sum(r['metrics'][k]*w for k, w in weights.items()) for r in train]
    total_val = [r['metrics']['loss/total'] for r in val]
    charts = []
    pdf = PdfPages(out/'training-report.pdf')

    def save(fig, slug, title, category, note):
        fig.savefig(out/(slug+'.png'), dpi=180, bbox_inches='tight')
        fig.savefig(out/(slug+'.svg'), bbox_inches='tight')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
        charts.append({'id': slug, 'title': title, 'category': category, 'note': note,
                       'png': slug+'.png', 'svg': slug+'.svg'})

    fig, ax = plt.subplots(figsize=(10, 4.8), layout='constrained')
    ax.plot(x, total_train, '-o', color=BLUE, ms=4, label=f'Logged train loss ({len(train)} observations)')
    ax.plot(vx, total_val, '-s', color=ORANGE, lw=2, ms=6, label=f'Validation mean ({len(val)} observations)')
    ax.scatter([selected_step+1], [min(total_val)], s=150, facecolor='none', edgecolor=GREEN, linewidth=2, zorder=5)
    ax.annotate(f'Selected: {min(total_val):.3f}', xy=(selected_step+1, min(total_val)), xytext=(-110, 20),
                textcoords='offset points', arrowprops={'arrowstyle': '->', 'color': GREEN}, color=GREEN)
    ax.set(title='Training and validation loss', xlabel='Optimizer iteration (log step + 1)', ylabel='Weighted total loss')
    ax.set_ylim(bottom=0); ax.legend(loc='upper right')
    save(fig, '01-loss', 'Training and validation loss', 'training',
         f'Lines connect {len(train)} training observations and {len(val)} validation observations. '
         'Each training point represents a logged batch. Validation uses five clips. '
         'Checkpoint selection uses validation loss and excludes the test set. Log step 0 appears as iteration 1.')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for ax, key, title in zip(axes, ['loss/diff', 'loss/stop'], ['Diffusion loss', 'Stop-token loss']):
        ax.plot(x, [r['metrics'][key] for r in train], '-o', color=BLUE, ms=3, label='Train (logged)')
        ax.plot(vx, [r['metrics'][key] for r in val], '-s', color=ORANGE, label='Validation')
        ax.set(title=title, xlabel='Optimizer iteration', ylabel='Loss', ylim=(0, None)); ax.legend()
    save(fig, '02-components', 'Diffusion and stop-token loss', 'training',
         'The two curves show which component drives the change in total loss. '
         'Lower loss alone cannot establish a change in perceived voice quality.')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    axes[0].plot(x, [r['metrics']['lr'] for r in train], '-o', color=BLUE, ms=4)
    axes[0].axvline(receipt['config']['warmup_steps'], color='gray', linestyle='--', label='Configured warmup end')
    axes[0].set(title='Logged learning rate', xlabel='Optimizer iteration', ylabel='Learning rate', ylim=(0, None))
    axes[0].ticklabel_format(axis='y', style='sci', scilimits=(0, 0)); axes[0].legend()
    axes[1].plot(x, [r['metrics']['grad_norm'] for r in train], '-o', color=GREEN, ms=4)
    axes[1].axhline(receipt['config']['max_grad_norm'], color=ORANGE, linestyle='--', label='Gradient clipping threshold')
    axes[1].set(title='Gradient norm', xlabel='Optimizer iteration', ylabel='L2 norm', ylim=(0, None)); axes[1].legend()
    save(fig, '03-optimizer', 'Learning rate and gradient norm', 'training',
         'The logger records the learning rate after scheduler.step(), so it may differ from the rate used for that update. '
         'The gradient plot shows the recorded norms and the configured clipping threshold.')

    highwater = defaultdict(dict)
    for r in records:
        for key in ['cuda_peak_allocated_gib', 'cuda_peak_reserved_gib']:
            highwater[r['step']+1][key] = max(highwater[r['step']+1].get(key, 0), r['metrics'][key])
    mx = sorted(highwater)
    fig, ax = plt.subplots(figsize=(10, 4.5), layout='constrained')
    for key, color, label in [('cuda_peak_allocated_gib', BLUE, 'Peak allocated'), ('cuda_peak_reserved_gib', ORANGE, 'Peak reserved')]:
        ax.step(mx, [highwater[i][key] for i in mx], where='post', color=color, label=label)
        ax.scatter(mx, [highwater[i][key] for i in mx], color=color, s=14)
    ax.set(title='PyTorch CUDA allocator high-water marks', xlabel='Optimizer iteration', ylabel='GiB', ylim=(0, 24))
    ax.legend(loc='lower right')
    ax.text(.02, .92, f"Final peaks: allocated {peak['peak_allocated_gib']:.2f} GiB · reserved {peak['peak_reserved_gib']:.2f} GiB",
            transform=ax.transAxes, bbox={'facecolor': 'white', 'edgecolor': 'none'})
    save(fig, '04-memory', 'Peak GPU memory during training', 'training',
         'Each point shows the highest GPU memory usage recorded by the PyTorch allocator up to that step. '
         'The logs do not include instantaneous memory use, system-wide memory use or GPU utilization per step.')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
    for label, offset, color, name in [('base', -.17, BLUE, 'Base'), ('adapter', .17, ORANGE, 'LoRA')]:
        means, lo, hi = [], [], []
        for idx in test_ids:
            values = [r['total'] for r in observations if r['condition'] == label and r['sample_index'] == idx]
            means.append(np.mean(values)); lo.append(np.mean(values)-min(values)); hi.append(max(values)-np.mean(values))
        axes[0].errorbar(np.arange(len(test_ids))+offset, means, yerr=[lo, hi], fmt='o', capsize=4, color=color, label=name)
    axes[0].set(title='Paired held-out test loss', xlabel='Test clip', ylabel='Total loss', xticks=range(len(test_ids)),
                xticklabels=[str(i+1) for i in test_ids], ylim=(0, None)); axes[0].legend()
    comp = ['loss/diff', 'loss/stop']
    for label, pos in [('base', 0), ('adapter', 1)]:
        bottom = 0
        for key, color in zip(comp, [BLUE, ORANGE]):
            mean = float(np.mean([r['losses'][key] for r in observations if r['condition'] == label]))
            axes[1].bar(pos, mean, bottom=bottom, color=color, label=key if pos == 0 else None, width=.55)
            axes[1].text(pos, bottom+mean/2, f'{mean:.3f}', ha='center', va='center', color='white', fontsize=10)
            bottom += mean
        axes[1].text(pos, bottom+.025, f'{bottom:.3f}', ha='center', weight='bold')
    axes[1].set(title=f"Test mean: {test['relative_change']*100:.1f}% change", xticks=[0, 1], xticklabels=['Base', 'LoRA'], ylabel='Mean loss')
    axes[1].legend(loc='upper right'); axes[1].set_ylim(0, max(test['mean_total_loss'].values())*1.3)
    save(fig, '05-heldout-test', 'Test loss before and after LoRA', 'evaluation',
         'The five test clips were held out of checkpoint selection. Each point averages three noise seeds for one clip. '
         'Error bars span the minimum and maximum across seeds. The sample size remains five independent clips. '
         'Both models used BF16 inference weights, which limits direct comparison with validation logs from training.')

    order = list(LABELS)
    asr_table = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout='constrained')
    for language, ax, title in [('ja', axes[0], 'Japanese: mean utterance CER'), ('id', axes[1], 'Indonesian: mean utterance WER')]:
        for field, offset, color, label in [('before_error_rate', -.19, BLUE, 'Before'), ('after_error_rate', .19, ORANGE, 'After')]:
            means = []
            for ref in order:
                subset = [r for r in paired if r['language'] == language and r['reference_id'] == ref]
                assert len(subset) == 10
                mean = float(np.mean([r[field] for r in subset]))*100
                means.append(mean)
                asr_table.append({'language': language, 'reference': ref, 'condition': label, 'utterances': len(subset), 'mean_utterance_error_percent': mean})
            bars = ax.bar(np.arange(len(order))+offset, means, width=.36, color=color, label=label)
            ax.bar_label(bars, labels=[f'{v:.1f}' for v in means], padding=3, fontsize=8)
        ax.set(title=title, ylabel='Mean utterance error (%)', xticks=range(len(order)), xticklabels=list(LABELS.values()))
        ax.tick_params(axis='x', rotation=30); ax.yaxis.set_major_formatter(PercentFormatter(xmax=100)); ax.legend()
        ax.set_ylim(0, max(1, ax.get_ylim()[1]*1.2))
    save(fig, '06-asr', 'Japanese and Indonesian transcription errors', 'evaluation',
         'Each bar averages utterance error rates for ten samples per reference and language (five sentences in two styles). '
         'The analysis excludes two extra generations from the final checkpoint to avoid double counting. '
         'It uses the benchmark rules for number normalization and recorded rechecks for some Japanese transcriptions. '
         'ASR scores do not measure speaker similarity or naturalness. '
         '*ASMR 1 remains a diagnostic reference because one earlier rating was inconclusive.')

    prompts = ['fractions', 'area_question', 'equation', 'take_break', 'check_understanding']
    prompt_labels = ['Fractions', 'Area question', 'Equation', 'Take a break', 'Understanding']
    keys = [(ref, style) for ref in order for style in ['neutral', 'calm_explanatory']]
    delta = np.empty((len(keys), len(prompts)))
    for i, (ref, style) in enumerate(keys):
        for j, prompt in enumerate(prompts):
            row = next(r for r in paired if r['language'] == 'ja' and r['reference_id'] == ref and r['style'] == style and r['prompt'] == prompt)
            delta[i, j] = (row['after_error_rate']-row['before_error_rate'])*100
    bound = max(1, float(np.max(np.abs(delta))))
    fig, ax = plt.subplots(figsize=(11, 6.8), layout='constrained')
    im = ax.imshow(delta, cmap='RdBu_r', vmin=-bound, vmax=bound, aspect='auto')
    ax.set(xticks=range(len(prompts)), xticklabels=prompt_labels, yticks=range(len(keys)),
           yticklabels=[LABELS[ref]+' · '+('neutral' if style == 'neutral' else 'calm') for ref, style in keys],
           title='Japanese transcription error change: after minus before')
    ax.grid(False)
    for i in range(len(keys)):
        for j in range(len(prompts)):
            ax.text(j, i, f'{delta[i,j]:+.1f}', ha='center', va='center', fontsize=9,
                    color='white' if abs(delta[i,j]) > bound*.65 else '#1f2937')
    fig.colorbar(im, ax=ax, label='Percentage points (red = higher error, blue = lower error)')
    save(fig, '07-japanese-errors', 'Change in Japanese transcription error by sentence', 'evaluation',
         'Each cell compares one audio pair. Red indicates a higher error rate and blue indicates a lower one. '
         'The chart does not test statistical significance. With the original game reference, ASR reported a different '
         'denominator in a Japanese fraction. Listening is needed to distinguish a synthesis error from an ASR error. '
         'All references feature the same speaker, Yuuka.')
    pdf.close()

    write_csv(out/'training-points.csv', [{'log_step': r['step'], 'iteration': r['step']+1, **r['metrics']} for r in train])
    write_csv(out/'validation-points.csv', [{'log_step': r['step'], 'iteration': r['step']+1, **r['metrics']} for r in val])
    test_manifest = [json.loads(line) for line in paths[3].read_text(encoding='utf-8').splitlines() if line.strip()]
    write_csv(out/'test-observations.csv', [{'condition': r['condition'], 'clip': r['sample_index']+1,
        'audio': test_manifest[r['sample_index']]['audio'], 'seed': r['seed'], 'total_loss': r['total'], **r['losses']} for r in observations])
    write_csv(out/'asr-summary.csv', asr_table)
    write_csv(out/'asr-paired.csv', paired)
    validation_change = (total_val[-1]/total_val[0]-1)*100
    contributions = {key: val[0]['metrics'][key]-val[-1]['metrics'][key] for key in ['loss/diff', 'loss/stop']}
    stop_share = contributions['loss/stop']/sum(contributions.values())*100
    data = {'run': run.name, 'optimizer_iterations': receipt['config']['num_iters'], 'train_points': len(train),
        'validation_points': len(val), 'validation_initial': total_val[0], 'validation_final': total_val[-1],
        'validation_change_percent': validation_change, 'test_change_percent': test['relative_change']*100,
        'stop_share_of_validation_drop_percent': stop_share, 'peak_allocated_gib': peak['peak_allocated_gib'],
        'peak_reserved_gib': peak['peak_reserved_gib'], 'unique_selected_benchmark_samples': len(paired),
        'figures': charts, 'sources': [{'path': str(p), 'sha256': digest(p)} for p in paths],
        'software': {'python': platform.python_version(), 'matplotlib': matplotlib.__version__, 'numpy': np.__version__},
        'no_training_or_inference_executed': True,
        'interpretation': 'Validation and paired test losses decreased; most validation improvement is in stop loss. No perceptual quality claim or extrapolation beyond logged observations.'}
    write_json(out/'report-data.json', data)
    metrics_html = ''.join(f'<div class="metric"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>' for label, value, detail in [
        ('Completed updates', str(receipt['config']['num_iters'])+' / '+str(receipt['config']['num_iters']), f"{receipt['dataset']['train']['clips']} train · {receipt['dataset']['val']['clips']} validation · {receipt['dataset']['test']['clips']} test"),
        ('Validation loss', f'{total_val[0]:.3f} → {total_val[-1]:.3f}', f'{validation_change:.1f}% across {len(val)} validation observations'),
        ('Change in mean test loss', f'{test["relative_change"]*100:.1f}%', '5 clips · 3 paired noise seeds'),
        ('Peak CUDA allocation', f'{peak["peak_allocated_gib"]:.2f} GiB', f'Reserved {peak["peak_reserved_gib"]:.2f} GiB')])
    cards = []
    for chart in charts:
        image = base64.b64encode((out/chart['png']).read_bytes()).decode()
        cards.append('<section class="chart" data-group="'+chart['category']+'" id="'+chart['id']+'"><div class="charthead"><h2>'+html.escape(chart['title'])+'</h2><span>'+
            '<a href="'+chart['png']+'" download>PNG</a> · <a href="'+chart['svg']+'" download>SVG</a></span></div><img src="data:image/png;base64,'+image+'" alt="'+html.escape(chart['title'])+'"><p>'+html.escape(chart['note'])+'</p></section>')
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Yuuka · Training report</title><style>:root{color-scheme:dark}body{max-width:1180px;margin:32px auto;padding:0 22px;background:#101522;color:#eef3fb;font:16px/1.65 system-ui}h1{font-size:34px;margin-bottom:8px}h2{font-size:22px}.sub,p small{color:#b8c6d9}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.metric,.note,.chart{background:#1c273a;border-radius:14px;padding:20px;margin:18px 0}.metric{display:flex;flex-direction:column;gap:6px;margin-bottom:0}.metric strong{font-size:25px}.metric small{color:#b8c6d9}.note{border-left:4px solid #53c8a0}.charthead{display:flex;align-items:center;justify-content:space-between;gap:16px}.chart img{width:100%;height:auto;background:white;border-radius:8px}.chart p{color:#c4d1e2}a{color:#b8d5ff}nav{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin:22px 0}button{font:inherit;padding:8px 18px;border:1px solid #6d83a4;border-radius:9px;background:transparent;color:white;cursor:pointer}button.active{background:#315791}.chart[hidden]{display:none}footer{color:#b8c6d9;padding:20px 0}.chart:target{outline:2px solid #b8d5ff}@media(max-width:850px){.metrics{grid-template-columns:repeat(2,1fr)}}@media(max-width:540px){.metrics{grid-template-columns:1fr}.charthead{display:block}h1{font-size:28px}.chart{padding:12px}}@media print{:root{color-scheme:light}body{background:white;color:black;max-width:none}.chart,.metric,.note{background:white;color:black}.chart p,footer,.sub{color:#333}.chart{break-inside:avoid;page-break-inside:avoid}.chart[hidden]{display:block}nav,.charthead span{display:none}}</style></head><body>
<p class="sub">YUUKA · LOCAL TRAINING REPORT</p>
<h1>Main LoRA run and evaluation</h1>
<p class="sub">''' + html.escape(run.name) + ''' · Seed 42 · One speaker (Yuuka) · All charts use saved logs and evaluations.</p>
<div class="metrics">''' + metrics_html + '''</div>
<div class="note"><strong>How to read the results</strong>
<p>Validation and test loss decreased. The stop-token component accounted for about ''' + f'{stop_share:.1f}%' + '''
of the drop in total validation loss. Listening tests are needed to assess speaker similarity and naturalness.
The charts show recorded observations only. The logs contain no classification accuracy or listener scores.</p>
<p>Automated screening selected 41 training clips. Nine also received individual review.
The ASR summary excludes two extra generations from the final checkpoint to avoid double counting.</p></div>
<nav aria-label="Filter charts"><button class="active" data-filter="all">All charts</button>
<button data-filter="training">Training</button><button data-filter="evaluation">Evaluation</button>
<a href="training-report.pdf" download>Download PDF (7 pages)</a> · <a href="report-data.json">Data and sources</a></nav>
''' + ''.join(cards) + '''
<footer>Raw data · <a href="training-points.csv" download>Training CSV</a> ·
<a href="validation-points.csv" download>Validation CSV</a> · <a href="test-observations.csv" download>Test CSV</a> ·
<a href="asr-summary.csv" download>ASR summary</a> · <a href="asr-paired.csv" download>ASR by pair</a>
<p>This report uses saved results without rerunning training or inference. The page embeds PNG charts for offline viewing.
The PDF, SVG and CSV files are in the same directory as this report.</p></footer>
<script>document.querySelectorAll('[data-filter]').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('.chart').forEach(c=>c.hidden=b.dataset.filter!=='all'&&c.dataset.group!==b.dataset.filter);document.querySelectorAll('[data-filter]').forEach(x=>x.classList.toggle('active',x===b));}));</script></body></html>'''
    with (out/'index.html').open('x', encoding='utf-8') as f:
        f.write(page)
    print(json.dumps({'report': str(out/'index.html'), 'figures': len(charts), 'train_points': len(train),
        'validation_points': len(val), 'validation_change_percent': validation_change,
        'test_change_percent': test['relative_change']*100, 'stop_share_of_validation_drop_percent': stop_share}, indent=2))
