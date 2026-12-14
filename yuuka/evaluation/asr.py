"""Shared Japanese/Indonesian ASR normalization and explicit local transcription."""
import re,unicodedata
from yuuka.data.curation import norm


def score(reference, hypothesis, language):
    """CER for Japanese, WER for Indonesian; neither measures speaker similarity."""
    from rapidfuzz.distance import Levenshtein
    expected, actual = normalize(reference, language), normalize(hypothesis, language)
    if not expected:
        raise ValueError('Reference transcript is empty after normalization')
    edits = Levenshtein.distance(expected, actual)
    return {'metric': 'CER' if language == 'ja' else 'WER',
            'edits': edits, 'reference_units': len(expected), 'error_rate': edits / len(expected)}


def transcribe_local(paths, language, model_dir, device='cpu'):
    """Explicit local ASR call. Importing this module never loads a model."""
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from math import gcd
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
    model = AutoModelForSpeechSeq2Seq.from_pretrained(str(model_dir), local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    recognizer = pipeline('automatic-speech-recognition', model=model, tokenizer=processor.tokenizer,
                          feature_extractor=processor.feature_extractor, device=device)
    results = []
    for path in paths:
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        audio = audio.mean(axis=1)
        divisor = gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
        with torch.inference_mode():
            result = recognizer({'raw': audio, 'sampling_rate': 16000},
                                generate_kwargs={'language': language, 'task': 'transcribe'})
        results.append({'audio': str(path), 'text': result['text'], 'language': language})
    return results

def normalize(text,language):
    text=unicodedata.normalize('NFKC',text).lower()
    if language=='id':
        numbers=['nol','satu','dua','tiga','empat','lima','enam','tujuh','delapan','sembilan','sepuluh']
        text=re.sub(r'\b(\d+)\s*/\s*(\d+)\b',r'\1 per \2',text)
        text=re.sub(r'\b(?:10|[0-9])\b',lambda m:numbers[int(m[0])],text)
        text=re.sub(r'\bcm\b','sentimeter',text);text=re.sub(r'\bx\b','eks',text)
        return re.sub(r'[^\w\s]',' ',text).split()
    numbers=['零','一','二','三','四','五','六','七','八','九','十']
    text=re.sub(r'\b([0-9])\s*/\s*([0-9])\b',lambda m:numbers[int(m[2])]+'分の'+numbers[int(m[1])],text)
    text=re.sub(r'(?<!\d)(?:10|[0-9])(?!\d)',lambda m:numbers[int(m[0])],text)
    return list(norm(text.replace('センチメートル','センチ').replace('cm','センチ').replace('x','エックス')))
