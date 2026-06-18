from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "data" / "genres"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "rocketship_model.joblib"

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif", ".mp4"}
SAMPLE_RATE = 22_050
MAX_AUDIO_SECONDS = 60
RANDOM_STATE = 42

# Genre folders that exist in data/genres/ — keys must match folder names exactly.
# The dataset scanner uses case-sensitive folder names, so "Pop" must stay as-is.
GENRE_DISPLAY_NAMES = {
    "country": "Country",
    "folk": "Folk",
    "Pop": "Pop",
    "rock": "Rock",
}

# Synthetic seed dataset is disabled — we train exclusively on the real MP3 dataset.
SEED_TRACKS_PER_GENRE = 0
SEED_TRACK_SECONDS = 6
SEED_DATASET_VERSION = "6.0"
