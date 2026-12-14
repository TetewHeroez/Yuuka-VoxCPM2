"""Maximum-usable-data recovery from a prior audit, with explicit artifact locations.

This module contains the reusable audit stages. Historical decisions and source
scripts remain immutable. No stage runs during import; output must be new.
"""
from pathlib import Path
import collections,hashlib,json,math,os,re,shutil,unicodedata
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from rapidfuzz.distance import Levenshtein
import jaconv
from yuuka.data.audio import native
from yuuka.runs import read_json,write_json,sha256 as sha

def norm(text):
    text=unicodedata.normalize('NFKC',text).lower()
    return ''.join(c for c in text if not unicodedata.category(c).startswith(('P','Z','C')))

def clean(t):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',t)).strip()

def comparable(t):return jaconv.kata2hira(norm(clean(t)))

def error(a,b):return Levenshtein.distance(comparable(a),comparable(b))/max(1,len(comparable(a)))

def lexical(t):
    z=comparable(t)
    if z in {'はい','いいえ','うん','ええ','あれ','えっ','おい','もう','ほら','そう','ふむ'}:return True
    return bool(z) and not bool(re.fullmatch('[ぁあぃいぅうぇえぉおっんふはへほー〜~]+',z))

def hallucination(t,original=''):
    z=comparable(t)
    return any(w in z and w not in comparable(original) for w in ['ご視聴','チャンネル登録','字幕','おやすみなさいおやすみなさい']) or bool(re.search(r'(.{2,12})\1{3,}',z))

def agrees(original,actual):
    a,b=comparable(original),comparable(actual)
    if not a or not b:return False
    distance=Levenshtein.distance(a,b)
    return distance/max(len(a),1)<=.35 or (len(a)>=5 and distance<=2)
class DatasetRecovery:
    """Paths are explicit; no dependency on a dated experiment directory."""
    def __init__(self, *, root, evidence, previous_dataset, baseline_run, comparison_run, output, integrity_receipt):
        for name,value in locals().copy().items():
            if name!='self':setattr(self,name,Path(value).resolve())

    def prepare(self):
        self.output.mkdir(exist_ok=False)
        for sub in ['audio', 'asr-input', 'beam5', 'beam1']:
            (self.output / sub).mkdir()
        records = read_json(self.evidence / 'dataset-final/curation.json')['records']
        by = {r['id']: r for r in records}
        prev = read_json(self.previous_dataset / 'decisions.json')
        assert records and len(by) == len(records)
        immutable = {}
        for run in [self.baseline_run, self.comparison_run]:
            for p in (run / 'checkpoints').rglob('*'):
                if p.is_file():
                    immutable[str(p)] = sha(p)
            for name in ['train.jsonl', 'val.jsonl', 'test.jsonl', 'run.json']:
                immutable[str(run / name)] = sha(run / name)
        for item in read_json(self.integrity_receipt)['files']:
            p = self.root / item['path']
            assert sha(p) == item['sha256']
            immutable[str(p)] = item['sha256']
        cfg = read_json(self.root / 'configs/asmr.json')
        masterpath = self.root / 'data' / cfg['working_master']
        receipt = read_json(self.root / 'data/processed/asmr/audit.json')
        assert sha(masterpath) == receipt['working_master_sha256']
        immutable[str(masterpath)] = sha(masterpath)
        decisions = []
        jobs = []
        with sf.SoundFile(masterpath) as master:
            for before in prev['records']:
                r = by[before['id']]
                d = {'id': r['id'], 'source': r['source'], 'previous_status': before['status'], 'previous_reasons': before['reasons'], 'original_text': r['text'], 'previous_text': before['text'], 'cached_asr': before['cached_asr'], 'duplicate_group': r['duplicate_group'], 'source_interval': before.get('source_interval'), 'event_scores': r['event_scores'], 'status': 'pending', 'reasons': [], 'human_verified': False}
                decisions.append(d)
                assert sha(self.root / r['audio']) == r['audio_sha256']
                if r['source'] == 'game':
                    assert sha(self.root / 'data' / r['original']['source']) == r['original']['source_sha256']
                x, sr = native(r, master, self.root)
                if not len(x) or not np.isfinite(x).all():
                    d.update(status='unrecoverable_audio', reasons=['empty_or_nonfinite_native_audio'])
                    continue
                channel_rms = np.sqrt(np.mean(x.astype('float64') ** 2, axis=0))
                mono = x.mean(1)
                mono_rms = float(np.sqrt(np.mean(mono.astype('float64') ** 2)))
                advantage = 20 * math.log10(max(float(max(channel_rms)), 1e-12) / max(mono_rms, 1e-12))
                channel = int(np.argmax(channel_rms)) if x.shape[1] > 1 and advantage > 3 else None
                if channel is not None:
                    mono = x[:, channel]
                d['signal'] = {'native_seconds': len(x) / sr, 'channel_rms': channel_rms.tolist(), 'mean_rms': mono_rms, 'selected_channel': channel, 'channel_advantage_db': advantage, 'native_peak': float(np.max(np.abs(x)))}
                if before['status'] == 'excluded_holdout':
                    d.update(status='excluded_holdout', reasons=['preserved_all_prior_validation_test_reference_protection'])
                    continue
                frame = max(1, round(sr * 0.02))
                n = len(mono) // frame
                energy = np.sqrt(np.mean(mono[:n * frame].reshape(n, frame).astype(float) ** 2, axis=1)) if n else np.zeros(1)
                threshold = max(10 ** (-75 / 20), float(np.max(energy)) * 10 ** (-45 / 20))
                active = np.flatnonzero(energy > threshold)
                if not len(active):
                    d.update(status='unrecoverable_audio', reasons=['no_detectable_signal_after_channel_recovery'])
                    continue
                lo = max(0, int(active[0] * frame - 0.25 * sr))
                hi = min(len(mono), int((active[-1] + 1) * frame + 0.25 * sr))
                d['trim_seconds'] = [lo / sr, (len(mono) - hi) / sr]
                y = mono[lo:hi]
                g = math.gcd(sr, 16000)
                y = resample_poly(y, 16000 // g, sr // g)
                peak = float(np.max(np.abs(y)))
                gain = min(1.0, 0.97 / max(peak, 1e-12))
                y = y * gain
                d['gain'] = gain
                d['duration'] = len(y) / 16000
                target = self.output / 'audio' / (d['id'] + '.wav')
                if before['status'] == 'auto_approved' and d['source'] == 'game':
                    assert sha(before['audio']) == before['audio_sha256']
                    shutil.copyfile(before['audio'], target)
                    y, _ = sf.read(target, dtype='float32')
                    d['duration'] = len(y) / 16000
                    d['trim_seconds'] = before['trim_seconds']
                    d['gain'] = before['resample_gain']
                else:
                    sf.write(target, y, 16000, subtype='PCM_24')
                d.update(audio=str(target), audio_sha256=sha(target))
                d['prepared_pcm_sha256'] = hashlib.sha256(np.round(y * 32767).astype('<i2').tobytes()).hexdigest()
                need = before['status'] != 'auto_approved' or d['source'] == 'asmr' or (not r['text'])
                if not need:
                    d.update(status='baseline_preserved', text=clean(before['text']), transcript_method='prior_approved_original_corroborated')
                    continue
                start = 0
                part = 0
                while start < len(y):
                    end = min(len(y), start + 27 * 16000)
                    if end < len(y):
                        a = max(start + 20 * 16000, end - 2 * 16000)
                        b = min(len(y), end + 16000)
                        energies = [(float(np.mean(y[q:q + 320].astype(float) ** 2)), q) for q in range(a, b, 320)]
                        end = min(energies)[1] + 160
                    chunk = y[start:end]
                    rms = float(np.sqrt(np.mean(chunk.astype(float) ** 2)))
                    asrgain = min(10 ** (30 / 20), 10 ** (-23 / 20) / max(rms, 1e-12), 0.95 / max(float(np.max(np.abs(chunk))), 1e-12))
                    jid = d['id'] + f'__part{part:02d}'
                    wav = self.output / 'asr-input' / (jid + '.wav')
                    sf.write(wav, chunk * asrgain, 16000, subtype='PCM_24')
                    jobs.append({'id': jid, 'parent': d['id'], 'audio': str(wav), 'start': start / 16000, 'end': end / 16000, 'asr_gain': asrgain})
                    start = end
                    part += 1
        write_json(self.output / 'prepared.json', {'records': decisions, 'jobs': jobs, 'immutable': immutable, 'prior_decisions_sha256': sha(self.previous_dataset / 'decisions.json')})
        print(json.dumps({'audited': len(decisions), 'ASR_jobs': len(jobs), 'old_statuses': dict(collections.Counter((d['previous_status'] for d in decisions)))}), flush=True)

    def asr(self, beam):
        import torch
        from transformers import WhisperProcessor, WhisperForConditionalGeneration
        torch.set_num_threads(6)
        torch.manual_seed(42)
        prepared = read_json(self.output / 'prepared.json')
        folder = self.output / ('beam' + str(beam))
        jobs = prepared['jobs']
        jobs = [j for j in jobs if not (folder / (j['id'] + '.json')).exists()]
        if not jobs:
            return
        processor = WhisperProcessor.from_pretrained(self.root / 'models/audit-whisper-large-v3-turbo', local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(self.root / 'models/audit-whisper-large-v3-turbo', local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
        for off in range(0, len(jobs), 4):
            batch = jobs[off:off + 4]
            audio = [sf.read(j['audio'], dtype='float32')[0] for j in batch]
            inputs = processor(audio, sampling_rate=16000, return_tensors='pt', return_attention_mask=True)
            inputs = {k: v.to('cuda', dtype=torch.float16 if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
            with torch.inference_mode():
                tokens = model.generate(**inputs, language='ja', task='transcribe', num_beams=beam, max_new_tokens=256, do_sample=False, return_timestamps=True)
            for j, ids in zip(batch, tokens):
                decoded = processor.tokenizer.decode(ids, skip_special_tokens=True, output_offsets=True)
                count = int((ids != model.config.pad_token_id).sum())
                write_json(folder / (j['id'] + '.json'), {**j, 'text': clean(decoded['text']), 'segments': decoded['offsets'], 'tokens': count, 'hit_token_limit': count >= 255, 'beam': beam, 'model': 'local Whisper large-v3-turbo', 'independent_model': False})
            print('ASR beam', beam, min(off + 4, len(jobs)), '/', len(jobs), flush=True)

    def finalize(self):
        prepared = read_json(self.output / 'prepared.json')
        records = prepared['records']
        jobs = collections.defaultdict(list)
        for j in prepared['jobs']:
            jobs[j['parent']].append(j)
        byoriginal = {r['id']: r for r in read_json(self.evidence / 'dataset-final/curation.json')['records']}
        protected = {comparable(r['text']) for r in byoriginal.values() if r['split'] in ['val', 'test', 'reference_holdout'] and r['text']}
        protected.update((comparable(d['original_text']) for d in records if d['status'] == 'excluded_holdout' and d['original_text']))
        rows = []
        for d in records:
            if d['status'] in ['excluded_holdout', 'unrecoverable_audio']:
                continue
            if d['status'] == 'baseline_preserved':
                rows.append(d)
                continue
            candidates = []
            for job in jobs[d['id']]:
                a = read_json(self.output / 'beam5' / (job['id'] + '.json'))
                b = read_json(self.output / 'beam1' / (job['id'] + '.json'))
                candidates.append((job, a, b))
            d['asr_evidence'] = [{'job': j['id'], 'beam5': a['text'], 'beam1': b['text'], 'agreement_cer': error(a['text'], b['text'])} for j, a, b in candidates]
            if len(candidates) == 1:
                _, a, b = candidates[0]
                original = clean(d['previous_text'] or d['original_text'])
                if original and lexical(original) and (agrees(original, a['text']) or agrees(original, b['text'])):
                    d.update(text=original, transcript_method='original_normalized_with_relaxed_ASR_corroboration', status='provisional')
                elif lexical(a['text']) and agrees(a['text'], b['text']) and (not hallucination(a['text'], original)) and (not a['hit_token_limit']):
                    d.update(text=clean(a['text']), transcript_method='recovered_from_two_decodes_same_model_with_channel_and_gain_recovery', status='provisional')
                elif d['previous_status'] == 'auto_approved' and lexical(original) and (not (error(original, a['text']) > 0.6 and error(original, b['text']) > 0.6)):
                    d.update(text=original, transcript_method='prior_approved_retained_moderate_ASR_uncertainty', status='provisional')
                else:
                    nonverbal = not lexical(d['original_text']) and (not lexical(a['text']) or hallucination(a['text'], original))
                    d.update(status='nonverbal_separate' if nonverbal else 'unreliable_transcript', reasons=['no_reliable_lexical_audio_text_pair_after_recovery'])
                    continue
                if hallucination(d['text'], d['original_text']) or not lexical(d['text']):
                    d.update(status='nonverbal_separate', reasons=['nonlexical_or_ASR_hallucination_no_fabricated_transcript'])
                    continue
                if d['source'] == 'game' and d['original_text'] and (not lexical(d['original_text'])):
                    d.update(status='nonverbal_separate', reasons=['source_annotation_is_nonlexical_vocal_event'])
                    continue
                rows.append(d)
            else:
                y, _ = sf.read(d['audio'], dtype='float32')
                children = []
                for job, a, b in candidates:
                    if not agrees(a['text'], b['text']) or hallucination(a['text'], d['original_text']) or a['hit_token_limit']:
                        continue
                    segments = a['segments']
                    for si, seg in enumerate(segments):
                        text = clean(seg['text'])
                        lo, hi = seg['timestamp']
                        if lo is None or hi is None or hi <= lo or (not lexical(text)) or hallucination(text, d['original_text']):
                            continue
                        prev = segments[si - 1]['timestamp'][1] if si else 0
                        nxt = segments[si + 1]['timestamp'][0] if si + 1 < len(segments) else job['end'] - job['start']
                        start = max(job['start'], job['start'] + max((prev + lo) / 2, lo - 0.15))
                        end = min(job['end'], job['start'] + min((hi + nxt) / 2, hi + 0.15))
                        if end - start < 0.2:
                            continue
                        cid = job['id'] + f'__segment{si:02d}'
                        wav = self.output / 'audio' / (cid + '.wav')
                        chunk = y[round(start * 16000):round(end * 16000)]
                        if not len(chunk):
                            continue
                        sf.write(wav, chunk, 16000, subtype='PCM_24')
                        child = {**d, 'id': cid, 'parent_id': d['id'], 'text': text, 'audio': str(wav), 'audio_sha256': sha(wav), 'duration': len(chunk) / 16000, 'segment_offset': [start, end], 'transcript_method': 'timestamped_ASR_segment_from_two_decode_agreement', 'status': 'provisional', 'prepared_pcm_sha256': hashlib.sha256(np.round(chunk * 32767).astype('<i2').tobytes()).hexdigest()}
                        rows.append(child)
                        children.append(cid)
                d.update(status='segmented_recovered' if children else 'unreliable_transcript', children=children, reasons=['long_source_split_into_timestamped_lexical_portions'] if children else ['no_reliable_lexical_segments_after_long_audio_recovery'])
        near = collections.defaultdict(set)
        for pair in read_json(self.evidence / 'signal-audit.json')['near_duplicates']:
            near[pair['left']].add(pair['right'])
            near[pair['right']].add(pair['left'])
        protected_ids = {d['id'] for d in records if d['status'] == 'excluded_holdout'}
        used_pcm = {}
        accepted = []
        accepted_ids = set()
        for d in sorted(rows, key=lambda x: (x['previous_status'] != 'auto_approved', x['id'])):
            parent = d.get('parent_id', d['id'])
            text = comparable(d['text'])
            if text in protected or near[parent] & protected_ids:
                d.update(status='excluded_holdout', reasons=['recovered_text_or_audio_matches_protected_holdout'])
                continue
            if d['prepared_pcm_sha256'] in used_pcm or near[parent] & accepted_ids:
                d.update(status='duplicate_recording', reasons=['exact_PCM_or_previously_verified_near_duplicate_audio'])
                continue
            used_pcm[d['prepared_pcm_sha256']] = d['id']
            accepted_ids.add(parent)
            d.update(status='auto_approved', reasons=['usable_audio_text_pair_with_declared_tolerable_annotation_uncertainty'])
            accepted.append(d)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.root / 'models/VoxCPM2', local_files_only=True, trust_remote_code=True)
        for d in accepted:
            d['estimated_tokens'] = len(tokenizer.encode(d['text'])) + math.ceil(math.ceil(d['duration'] * 25) / 4) + 2
            assert d['estimated_tokens'] <= 512, (d['id'], d['estimated_tokens'])
            assert sha(d['audio']) == d['audio_sha256']
        intervals = []
        for d in accepted:
            if d['source'] == 'asmr':
                lo = d['source_interval'][0] + d['trim_seconds'][0] + d.get('segment_offset', [0, 0])[0]
                intervals.append((lo, lo + d['duration'], d['id']))
        for a, b in zip(sorted(intervals), sorted(intervals)[1:]):
            assert b[0] >= a[1] - 0.001, ('overlapping_training_audio', a, b)
        for p, digest in prepared['immutable'].items():
            assert sha(p) == digest, p
        with (self.output / 'train.jsonl').open('x', encoding='utf-8') as f:
            for d in accepted:
                f.write(json.dumps({k: d[k] for k in ['audio', 'text', 'duration']}, ensure_ascii=False) + '\n')
        for split in ['val', 'test']:
            shutil.copyfile(self.baseline_run / (split + '.jsonl'), self.output / (split + '.jsonl'))
        accepted_parents = {d.get('parent_id', d['id']) for d in accepted}
        prior_approved = {d['id'] for d in records if d['previous_status'] == 'auto_approved'}
        missinggame = [d for d in records if d['source'] == 'game' and (not d['original_text'])]
        summary = {'original_clips_audited': len(records), 'training_rows': len(accepted), 'unique_original_clips_used': len(accepted_parents), 'training_seconds': sum((d['duration'] for d in accepted)), 'prior542_retained': len(prior_approved & accepted_parents), 'prior542_removed': [d['id'] for d in records if d['id'] in prior_approved - accepted_parents], 'newly_recovered_original_clips': len(accepted_parents - prior_approved), 'original_statuses': dict(collections.Counter((d['status'] for d in records))), 'by_source': {s: {'clips': sum((d['source'] == s for d in accepted)), 'seconds': sum((d['duration'] for d in accepted if d['source'] == s))} for s in ['game', 'asmr']}, 'missing_game77': {'total': len(missinggame), 'used': sum((d['id'] in accepted_parents for d in missinggame)), 'statuses': dict(collections.Counter((d['status'] for d in missinggame)))}, 'previous315_by_exact_rejection_reason': dict(collections.Counter(('|'.join(d['previous_reasons']) for d in records if d['previous_status'] == 'rejected'))), 'remaining_exclusion_reasons': dict(collections.Counter((z for d in records if d['id'] not in accepted_parents for z in d['reasons']))), 'human_verified': False, 'validation_test_unchanged': True, 'no_classifier_rejection': True, 'no_text_only_deduplication_within_train': True, 'ASMR_channel_policy': 'Select highest-energy whole channel when arithmetic mean loses >3 dB; no channel switching or denoising. New copies only.', 'ASR_limit': 'Two decodes of the same Whisper model are correlated evidence, not independent verification. Minor annotation uncertainty accepted.', 'asmr_evaluation_limit': 'Reference clips/groups and 10s buffers held out, but benchmark and training share the ASMR recording.'}
        write_json(self.output / 'decisions.json', {'records': records, 'accepted': accepted, 'summary': summary, 'immutable': prepared['immutable']})
        write_json(self.output / 'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def align_recovery(draft_dir, model_dir):
    """Align lexical portions using local Whisper; explicitly called only."""
    draft_dir,model_dir=Path(draft_dir),Path(model_dir)
    import torch
    from transformers import WhisperProcessor,WhisperForConditionalGeneration
    torch.set_num_threads(6);torch.manual_seed(42)
    out=draft_dir/'alignment';out.mkdir(exist_ok=True)
    audit=read_json(draft_dir/'decisions.json');prepared=read_json(draft_dir/'prepared.json')
    parents={r['parent_id'] for r in audit['accepted'] if 'parent_id' in r}
    parents.update(r['id'] for r in audit['records'] if r['status']=='unreliable_transcript' and (lexical(r['original_text']) or lexical(r['cached_asr'])))
    jobs=[j for j in prepared['jobs'] if j['parent'] in parents]
    processor=WhisperProcessor.from_pretrained(model_dir,local_files_only=True)
    model=WhisperForConditionalGeneration.from_pretrained(model_dir,local_files_only=True,torch_dtype=torch.float16,attn_implementation='eager').to('cuda').eval()
    for i,j in enumerate(jobs):
        if (out/(j['id']+'.json')).exists():continue
        x,_=sf.read(j['audio'],dtype='float32');inputs=processor(x,sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
        inputs={k:v.to('cuda',dtype=torch.float16 if v.is_floating_point() else v.dtype) for k,v in inputs.items()}
        with torch.inference_mode():result=model.generate(**inputs,language='ja',task='transcribe',num_beams=1,max_new_tokens=256,do_sample=False,return_timestamps=True,return_token_timestamps=True,return_dict_in_generate=True)
        ids=result['sequences'][0].cpu().tolist();times=result['token_timestamps'][0].cpu().tolist()
        write_json(out/(j['id']+'.json'),{**j,'text':processor.tokenizer.decode(ids,skip_special_tokens=True),'token_ids':ids,'token_times':times,
            'prefixes':[processor.tokenizer.decode(ids[:k+1],skip_special_tokens=True) for k in range(len(ids))]})
        print('Word alignment recovery',i+1,'/',len(jobs),flush=True)



def core(t):
    if comparable(t) in {'はい','いいえ','うん','ええ'}:return clean(t),0
    m=re.match(r'^[ぁあぃいぅうぇえぉっんふはへほー〜~、。…!！?？\s,.-]*',t)
    return clean(t[m.end():]),m.end()


def finalize_lexical_dataset(draft_dir, final_dir, baseline_run, model_dir, phonetic_overrides=None):
    """Publish new training copies after timestamp recovery; preserve the draft."""
    import copy,csv
    draft_dir,final_dir,baseline_run=map(Path,(draft_dir,final_dir,baseline_run))
    audit=read_json(draft_dir/'decisions.json');prepared=read_json(draft_dir/'prepared.json')
    by={d['id']:d for d in audit['records']};jobs={j['id']:j for j in prepared['jobs']}
    final_dir.mkdir(exist_ok=False);(final_dir/'audio').mkdir()
    accepted=[copy.deepcopy(d) for d in audit['accepted'] if 'parent_id' not in d]
    recovered=[];alignment_decisions=[]
    for p in sorted((draft_dir/'alignment').glob('*.json')):
        a=read_json(p);parent=by[a['parent']];job=jobs[a['id']]
        b=read_json(draft_dir/'beam1'/p.name);c=read_json(draft_dir/'beam5'/p.name)
        text,cut=core(a['text']);bcore,_=core(b['text']);ccore,_=core(c['text']);cached,_=core(parent['cached_asr'])
        ok=lexical(text) and not hallucination(text,parent['original_text']) and (agrees(text,bcore) or agrees(text,ccore) or agrees(text,cached))
        reason='no_reliable_lexical_segment'
        if ok:
            prefixes=a['prefixes'];times=a['token_times'];valid=[];previous=''
            for k,prefix in enumerate(prefixes):
                if '\ufffd' in prefix:continue
                added=prefix[len(previous):] if prefix.startswith(previous) else ''
                if len(prefix)>cut and norm(added):valid.append(k)
                previous=prefix
            if valid:
                first,last=valid[0],valid[-1]
                lo=max(0,times[first]-.18)
                endtoken=times[last+1] if last+1<len(times) else times[last]+.4
                hi=min(job['end']-job['start'],min(endtoken,times[last]+.8)+.20)
                if .18<=hi-lo<=30 and len(comparable(text))/(hi-lo)>=.4:
                    y,_=sf.read(parent['audio'],dtype='float32');start=job['start']+lo;end=job['start']+hi
                    x=y[round(start*16000):round(end*16000)];cid=a['id']+'__lexical';wav=final_dir/'audio'/(cid+'.wav')
                    sf.write(wav,x,16000,subtype='PCM_24')
                    d={**copy.deepcopy(parent),'id':cid,'parent_id':parent['id'],'text':text,'status':'auto_approved',
                        'reasons':['lexical_portion_recovered_using_token_timestamps_and_decode_corroboration'],
                        'audio':str(wav),'audio_sha256':sha(wav),'duration':len(x)/16000,'segment_offset':[start,end],
                        'transcript_method':'token_timestamp_lexical_crop_without_nonverbal_prefix','alignment_evidence':str(p),
                        'prepared_pcm_sha256':hashlib.sha256(np.round(x*32767).astype('<i2').tobytes()).hexdigest()}
                    accepted.append(d);recovered.append(cid);reason='accepted_lexical_crop'
        alignment_decisions.append({'job':a['id'],'text':text,'decision':reason})
    # Caller-supplied corrections remain explicit audit decisions, never fabricated speech.
    for clip_id, correction in (phonetic_overrides or {}).items():
        d=copy.deepcopy(by[clip_id])
        if not lexical(correction['text']) or not correction.get('reason'):
            raise ValueError('Override requires lexical text and a recorded reason')
        d.update(status='auto_approved',text=clean(correction['text']),
                 transcript_method='explicit_transcript_correction',reasons=[correction['reason']])
        accepted.append(d)
    # Update original-source statuses and explain unrecoverable nonverbal events accurately.
    parents={d.get('parent_id',d['id']) for d in accepted}
    for d in by.values():
        if d['id'] in parents and d['status']!='auto_approved':
            d.update(status='segmented_recovered' if any(r.get('parent_id')==d['id'] for r in accepted) else 'auto_approved',
                     reasons=['lexical_pair_recovered_in_final_dataset'])
        elif d['id'] not in parents and d['status']=='segmented_recovered':d.update(status='unreliable_transcript',reasons=['no_reliable_lexical_crop_after_alignment'])
        if d['id'] not in parents and d['source']=='game' and any(s in d['id'] for s in ['Battle_Damage','Battle_Shout']):
            d.update(status='nonverbal_separate',reasons=['short_nonlexical_damage_or_effort_vocalization'])
    protected=[d for d in prepared['records'] if d['status']=='excluded_holdout']
    holdtexts={comparable(d['original_text']) for d in protected if d['original_text']}
    pcm=set();kept=[]
    for d in accepted:
        assert comparable(d['text']) not in holdtexts
        assert d['prepared_pcm_sha256'] not in pcm,d['id'];pcm.add(d['prepared_pcm_sha256'])
        if Path(d['audio']).parent!=final_dir/'audio':
            target=final_dir/'audio'/Path(d['audio']).name;shutil.copyfile(d['audio'],target);d['audio']=str(target)
        assert sha(d['audio'])==d['audio_sha256'];kept.append(d)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=True)
    for d in kept:
        d['estimated_tokens']=len(tokenizer.encode(d['text']))+math.ceil(math.ceil(d['duration']*25)/4)+2
        assert d['estimated_tokens']<=512
    intervals=[]
    for d in kept:
        if d['source']=='asmr':
            start=d['source_interval'][0]+d['trim_seconds'][0]+d.get('segment_offset',[0,0])[0]
            intervals.append((start,start+d['duration'],d['id']))
    for a,b in zip(sorted(intervals),sorted(intervals)[1:]):assert b[0]>=a[1]-.001,(a,b)
    for p,digest in audit['immutable'].items():assert sha(p)==digest
    with (final_dir/'train.jsonl').open('x',encoding='utf-8') as f:
        for d in kept:f.write(json.dumps({k:d[k] for k in ['audio','text','duration']},ensure_ascii=False)+'\n')
    for split in ['val','test']:shutil.copyfile(baseline_run/(split+'.jsonl'),final_dir/(split+'.jsonl'))
    summary=copy.deepcopy(audit['summary']);originals=list(by.values());parents={d.get('parent_id',d['id']) for d in kept}
    prior={d['id'] for d in originals if d['previous_status']=='auto_approved'}
    summary.update(training_rows=len(kept),unique_original_clips_used=len(parents),training_seconds=sum(d['duration'] for d in kept),
        prior542_retained=len(parents&prior),prior542_removed=sorted(prior-parents),newly_recovered_original_clips=len(parents-prior),
        original_statuses=dict(collections.Counter(d['status'] for d in originals)),
        by_source={s:{'clips':sum(d['source']==s for d in kept),'seconds':sum(d['duration'] for d in kept if d['source']==s)} for s in ['game','asmr']},
        remaining_exclusion_reasons=dict(collections.Counter(z for d in originals if d['id'] not in parents for z in d['reasons'])),
        lexical_timestamp_crops=len(recovered))
    missing=[d for d in originals if d['source']=='game' and not d['original_text']]
    summary['missing_game77']={'total':len(missing),'used':sum(d['id'] in parents for d in missing),'statuses':dict(collections.Counter(d['status'] for d in missing))}
    write_json(final_dir/'decisions.json',{'records':originals,'accepted':kept,'summary':summary,'immutable':audit['immutable'],'alignment_decisions':alignment_decisions})
    write_json(final_dir/'summary.json',summary)
    with (final_dir/'decisions.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','source','previous_status','status','reasons','original_text','training_rows']);w.writeheader()
        for d in originals:w.writerow({k:d[k] for k in ['id','source','previous_status','status','original_text']}|{'reasons':';'.join(d['reasons']),'training_rows':sum(r.get('parent_id',r['id'])==d['id'] for r in kept)})
    return summary
