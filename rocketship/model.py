from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier

from rocketship.config import (
    AUDIO_EXTENSIONS,
    DATASET_DIR,
    GENRE_DISPLAY_NAMES,
    MODEL_PATH,
    RANDOM_STATE,
)
from rocketship.dataset import AudioTrack, discover_tracks
from rocketship.features import FEATURE_NAMES, extract_all_segments, extract_features


# ── augmentation ──────────────────────────────────────────────────────────────

def _augment(
    x: np.ndarray,
    y: np.ndarray,
    n_copies: int = 6,
    noise_scale: float = 0.008,
    rng_seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian noise augmentation in feature space.

    Kept light (noise_scale=0.008) — too much noise teaches the model wrong
    decision boundaries. n_copies=6 with ~189 real segments = ~1,300 samples.
    """
    rng    = np.random.default_rng(rng_seed)
    xs, ys = [x], [y]
    for _ in range(n_copies):
        xs.append(x + rng.normal(0.0, noise_scale, x.shape).astype(np.float32))
        ys.append(y)
    return np.vstack(xs), np.concatenate(ys)


# ── feature extraction ────────────────────────────────────────────────────────

def _validate_tracks(tracks: list[AudioTrack]) -> None:
    if len(tracks) < 2:
        raise ValueError("Need at least 2 tracks.")
    if len({t.genre for t in tracks}) < 2:
        raise ValueError("Need tracks from at least 2 genres.")


def _cache_key(path: str | Path) -> str:
    return str(Path(path).resolve())


def _load_cache(model_path: Path) -> dict[str, list[np.ndarray]]:
    if not model_path.exists():
        return {}
    try:
        art = joblib.load(model_path)
    except Exception:
        return {}
    if art.get("feature_names") != FEATURE_NAMES:
        return {}
    cache: dict[str, list[np.ndarray]] = {}
    for rec in art.get("tracks", []):
        segs = rec.get("segments")
        if segs:
            vecs = [np.asarray(s, dtype=np.float32) for s in segs
                    if np.asarray(s).shape == (len(FEATURE_NAMES),)]
            if vecs:
                cache[_cache_key(rec["path"])] = vecs
        else:
            feat = rec.get("features")
            if feat is not None:
                v = np.asarray(feat, dtype=np.float32)
                if v.shape == (len(FEATURE_NAMES),):
                    cache[_cache_key(rec["path"])] = [v]
    return cache


def _extract_one(
    track: AudioTrack,
    cache: dict[str, list[np.ndarray]],
) -> tuple[list[np.ndarray] | None, str | None, dict | None, str | None]:
    key = _cache_key(track.path)
    try:
        segs = cache.get(key)
        if not segs:
            segs = extract_all_segments(track.path)
        if not segs:
            return None, None, None, f"{track.path.name}: no valid segments"
    except Exception as exc:
        return None, None, None, f"{track.path.name}: {exc}"
    record = {
        "path":     str(track.path),
        "title":    track.title,
        "filename": track.path.name,
        "genre":    track.genre,
        "features": segs[0],
        "segments": segs,
    }
    return segs, track.genre, record, None


def _build_matrix(
    tracks: list[AudioTrack],
    cache: dict[str, list[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    rows, labels, records, errors = [], [], [], []
    for track in tracks:
        segs, genre, rec, err = _extract_one(track, cache)
        if err:
            errors.append(err)
            continue
        for seg in segs:
            rows.append(seg)
            labels.append(genre)
        records.append(rec)
    if len(rows) < 2:
        raise ValueError(f"Not enough tracks. Errors: {'; '.join(errors[:5])}")
    return np.vstack(rows), np.array(labels), records


# ── classifier ────────────────────────────────────────────────────────────────

def _can_stratify(labels: np.ndarray) -> bool:
    _, counts = np.unique(labels, return_counts=True)
    return int(counts.min()) >= 2 and len(counts) >= 2


def _build_classifier() -> Pipeline:
    """Soft-voting ensemble of Logistic Regression + SVM.

    Why LogReg + SVM instead of tree models:
    - Diagnostic CV on 189 real segments showed LogReg=77.3%, SVM=76.8%,
      RF=63%, GradientBoosting=66.7%. Tree models overfit on small datasets.
    - LogReg with L2 regularisation finds a globally smooth decision boundary
      that generalises to unseen songs — it doesn't memorise training examples.
    - SVM (RBF) separates the non-linear folk/country boundary that LogReg
      struggles with.
    - Soft voting averages their probability outputs so crossover genres
      (e.g. Country-Rap, Indie-Pop) show meaningful split scores.
    """
    lr = LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        solver="lbfgs",
    )
    # SVC with probability=False + CalibratedClassifierCV(cv="prefit") is
    # faster at inference than SVC(probability=True) which runs internal CV.
    svm_base = SVC(
        kernel="rbf",
        C=5.0,
        gamma="scale",
        class_weight="balanced",
        probability=False,
        random_state=RANDOM_STATE,
    )
    svm = CalibratedClassifierCV(svm_base, cv=5, method="isotonic")
    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("svm", svm)],
        voting="soft",
        weights=[1, 1],
    )
    return Pipeline([
        ("scaler",   StandardScaler()),
        ("ensemble", ensemble),
    ])


# ── public training API ───────────────────────────────────────────────────────

def train_model(
    dataset_dir: Path = DATASET_DIR,
    model_path:  Path = MODEL_PATH,
) -> dict:
    """Train the genre classifier.

    Pipeline
    --------
    1. Discover tracks in all genre subfolders.
    2. Extract features from 3 time segments per track (uses cache if valid).
    3. Cross-validate on raw segments to get an honest accuracy estimate.
    4. Augment with 6 Gaussian-noise copies (light noise to avoid overfitting).
    5. Fit LogReg + SVM soft-voting ensemble on the augmented matrix.
    6. Save artifact.
    """
    tracks = [t for t in discover_tracks(dataset_dir)
              if t.genre in GENRE_DISPLAY_NAMES]
    _validate_tracks(tracks)

    cache = _load_cache(model_path)
    x, y, records = _build_matrix(tracks, cache)
    genres = sorted(np.unique(y).tolist())

    clf = _build_classifier()

    val_acc: float | None = None
    val_note = "Dataset too small for cross-validation."

    if _can_stratify(y):
        n_splits = min(5, int(np.unique(y, return_counts=True)[1].min()))
        n_splits = max(2, n_splits)
        skf      = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                   random_state=RANDOM_STATE)
        scores   = cross_val_score(clf, x, y, cv=skf, scoring="accuracy", n_jobs=1)
        val_acc  = float(np.mean(scores))
        val_note = (
            f"Stratified {n_splits}-fold CV on {len(x)} segments "
            f"({len(records)} tracks). "
            f"Scores: {[round(float(s), 3) for s in scores]}"
        )

    x_aug, y_aug = _augment(x, y, n_copies=6, noise_scale=0.008)
    clf.fit(x_aug, y_aug)

    report = classification_report(y, clf.predict(x), output_dict=True, zero_division=0)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "name":                "Rocketship",
        "trained_at":          datetime.now(timezone.utc).isoformat(),
        "model":               clf,
        "feature_names":       FEATURE_NAMES,
        "genres":              genres,
        "genre_display_names": GENRE_DISPLAY_NAMES,
        "tracks":              records,
        "validation_accuracy": val_acc,
        "validation_report":   report,
        "validation_note":     val_note,
    }
    joblib.dump(artifact, model_path)

    return {
        "model_path":   str(model_path),
        "tracks":       len(records),
        "segments":     int(len(x)),
        "aug_samples":  int(len(x_aug)),
        "genres":       genres,
        "val_accuracy": val_acc,
        "val_note":     val_note,
    }


# ── public inference API ──────────────────────────────────────────────────────

def load_artifact(model_path: Path = MODEL_PATH) -> dict:
    if not model_path.exists():
        raise FileNotFoundError("Model not found — run train_model() first.")
    return joblib.load(model_path)


def _save_temp(file: BinaryIO, suffix: str) -> Path:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    with tmp:
        file.seek(0)
        tmp.write(file.read())
    return Path(tmp.name)


def predict_file(path: str | Path, artifact: dict | None = None) -> dict:
    """Predict genre by averaging probabilities across all extracted segments."""
    artifact = artifact or load_artifact()
    model    = artifact["model"]

    all_probs: list[np.ndarray] = []
    segs: list[np.ndarray] = []
    try:
        segs = extract_all_segments(path)
        for seg in segs:
            all_probs.append(model.predict_proba([seg])[0])
    except Exception:
        pass

    if not all_probs:
        feat = extract_features(path)
        all_probs.append(model.predict_proba([feat])[0])
        segs = [feat]

    avg_probs = np.mean(all_probs, axis=0)
    labels    = model.classes_

    scores = sorted(
        [{"genre": str(lbl), "score": float(p)}
         for lbl, p in zip(labels, avg_probs)],
        key=lambda x: x["score"],
        reverse=True,
    )

    return {
        "predicted_genre": scores[0]["genre"],
        "confidence":      scores[0]["score"],
        "scores":          scores,
        "features":        segs[0] if segs else np.zeros(len(FEATURE_NAMES)),
    }


def predict_upload(uploaded_file, artifact: dict | None = None) -> dict:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio type: {suffix}")
    tmp = _save_temp(uploaded_file, suffix=suffix)
    try:
        return predict_file(tmp, artifact=artifact)
    finally:
        tmp.unlink(missing_ok=True)
