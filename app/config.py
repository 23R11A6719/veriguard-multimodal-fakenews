import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = BASE_DIR / "uploads"
STATIC_DIR = BASE_DIR / "static"
MODEL_CACHE_DIR = DATA_DIR / "whisper_cache"

for directory in (DATA_DIR, UPLOAD_DIR, STATIC_DIR, MODEL_CACHE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "veriguard.db"
ENSEMBLE_MODEL_PATH = DATA_DIR / "ensemble_model.pkl"

HOST = os.getenv("VERIGUARD_HOST", "127.0.0.1")
PORT = int(os.getenv("VERIGUARD_PORT", "8000"))

# Credibility thresholds
VERIFIED_THRESHOLD = 70.0
SUSPICIOUS_THRESHOLD = 45.0

# Image / Video forensic settings
ELA_QUALITY = 90
ELA_SCALE = 15
VIDEO_SAMPLE_FRAMES = 5

# Speech-to-text model (CTranslate2 faster-whisper)
WHISPER_MODEL_SIZE = os.getenv("VERIGUARD_WHISPER_MODEL", "tiny.en")
GEMINI_DEFAULT_MODEL = os.getenv("VERIGUARD_GEMINI_MODEL", "gemini-2.5-flash")
