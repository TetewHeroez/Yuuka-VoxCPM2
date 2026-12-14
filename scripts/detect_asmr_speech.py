"""Compatibility CLI for the original ASMR sample VAD workflow."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yuuka.data.transcription import detect_speech, vad_main as main
INPUT = Path('data/samples/Yuuka_ASMR_test.wav')
OUTPUT = Path('data/transcripts/asmr/vad_candidates.csv')
SAMPLE_RATE = 16000
OFFSET_SECONDS = 300.0

def __getattr__(name):
    if name == 'OPTIONS':
        from yuuka.data.transcription import get_vad_options
        return get_vad_options()
    raise AttributeError(name)

if __name__ == '__main__':
    raise SystemExit(main())
