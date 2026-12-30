"""Every path and every number the project depends on, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPEAKERS_DIR = DATA_DIR / "registered_speakers"   # one folder per registered person
UNKNOWN_DIR = DATA_DIR / "unknown_speakers"       # people who must be answered "Unknown"
INDEX_FILE = SPEAKERS_DIR / "speakers.json"
HISTORY_DB = DATA_DIR / "history.db"
MODEL_FILE = ROOT / "pretrained_models" / "ecapa" / "embedding_model.ckpt"
EMOTION_WEIGHTS = ROOT / "pretrained_models" / "wavlm" / "wavlm_base_plus.pth"
EMOTION_MODEL = ROOT / "voice" / "emotion_model.npz"
RESULTS_DIR = ROOT / "results"

SAMPLE_RATE = 16000
HOP = 160            # 10 ms between frames
VAD_FRAME = 480      # 30 ms
PITCH_FRAME = 800    # 50 ms: at least 3 periods of a 60 Hz voice
F0_MIN, F0_MAX = 60.0, 450.0

MIN_SPEECH_SECONDS = 1.5   # less speech than this is not enough to decide
RECORD_SECONDS = 8
