from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from rocketship.config import AUDIO_EXTENSIONS, DATASET_DIR, MODEL_DIR


@dataclass(frozen=True)
class AudioTrack:
    path: Path
    genre: str

    @property
    def title(self) -> str:
        return self.path.stem.replace("_", " ").replace("-", " ").strip()


def ensure_project_dirs() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_name(value: str, fallback: str = "untitled") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "", value).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned or fallback


def genre_dir(genre: str, dataset_dir: Path = DATASET_DIR) -> Path:
    return dataset_dir / sanitize_name(genre.lower(), fallback="unknown")


def discover_tracks(dataset_dir: Path = DATASET_DIR) -> list[AudioTrack]:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    tracks: list[AudioTrack] = []

    for folder in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        genre = folder.name
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                tracks.append(AudioTrack(path=path, genre=genre))

    return tracks


def dataset_summary(dataset_dir: Path = DATASET_DIR) -> pd.DataFrame:
    rows = [
        {
            "Genre": track.genre,
            "Song": track.path.name,
            "Path": str(track.path),
        }
        for track in discover_tracks(dataset_dir)
    ]
    return pd.DataFrame(rows, columns=["Genre", "Song", "Path"])


def save_uploaded_track(uploaded_file, genre: str, dataset_dir: Path = DATASET_DIR) -> Path:
    target_dir = genre_dir(genre, dataset_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    original_name = Path(uploaded_file.name)
    safe_stem = sanitize_name(original_name.stem, fallback="track")
    suffix = original_name.suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio type: {suffix}")

    target_path = target_dir / f"{safe_stem}{suffix}"
    counter = 1
    while target_path.exists():
        target_path = target_dir / f"{safe_stem}_{counter}{suffix}"
        counter += 1

    with target_path.open("wb") as destination:
        uploaded_file.seek(0)
        shutil.copyfileobj(uploaded_file, destination)

    return target_path
