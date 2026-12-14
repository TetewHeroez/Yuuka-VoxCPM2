"""Windows-friendly entry point for Yuuka TTS Studio."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yuuka.studio import main
if __name__ == '__main__':
    main()
