from __future__ import annotations

import pandas as pd
import streamlit as st

from rocketship.config import AUDIO_EXTENSIONS, GENRE_DISPLAY_NAMES, MODEL_PATH, SEED_TRACKS_PER_GENRE
from rocketship.dataset import ensure_project_dirs
from rocketship.model import load_artifact, predict_upload, train_model
from rocketship.seed_dataset import ensure_seed_dataset


st.set_page_config(
    page_title="Rocketship",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SUPPORTED_TYPES = sorted(extension.lstrip(".") for extension in AUDIO_EXTENSIONS)
REQUIRED_GENRES = set(GENRE_DISPLAY_NAMES)
MIN_REQUIRED_TRACKS = max(len(REQUIRED_GENRES), 4)  # at least one track per genre

GENRE_ICONS = {
    "rock": "🎸", "classical": "🎻", "pop": "🎤", "hip_hop_rap": "🎧",
    "jazz": "🎷", "country": "🤠", "electronic": "⚡", "blues": "🎵",
    "reggae": "🌿", "metal": "🤘", "disco": "🪩", "folk": "🪕",
    "r_and_b": "🎶", "soul": "✨", "funk": "🕺", "latin": "💃",
    "edm": "🔊", "punk": "⚡",
}


def display_genre(genre: str) -> str:
    return GENRE_DISPLAY_NAMES.get(genre, genre.replace("_", " ").title())


def display_title(title: str) -> str:
    return title.replace("_", " ").replace("-", " ").title()


def genre_icon(genre: str) -> str:
    return GENRE_ICONS.get(genre, "🎵")


def artifact_needs_refresh(artifact: dict | None) -> bool:
    if artifact is None:
        return True
    genres = set(artifact.get("genres", []))
    tracks = artifact.get("tracks", [])
    return not REQUIRED_GENRES.issubset(genres) or len(tracks) < MIN_REQUIRED_TRACKS


@st.cache_resource(show_spinner=False)
def prepare_engine() -> dict:
    ensure_project_dirs()
    ensure_seed_dataset()
    # On Streamlit Cloud the model is committed to the repo — just load it.
    # Only retrain locally when the artifact is missing or stale.
    if MODEL_PATH.exists():
        try:
            artifact = load_artifact()
            if not artifact_needs_refresh(artifact):
                return artifact
        except Exception:
            pass
    # Retrain only if we have local training data available
    from rocketship.dataset import discover_tracks
    tracks = [t for t in discover_tracks() if t.genre in GENRE_DISPLAY_NAMES]
    if len(tracks) >= MIN_REQUIRED_TRACKS:
        train_model()
        return load_artifact()
    # No data and no model — cannot proceed
    if not MODEL_PATH.exists():
        st.error("No trained model found. Add audio files to data/genres/ and retrain.")
        st.stop()
    return load_artifact()


# ── CSS + animations ──────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  --bg:          #07090f;
  --bg2:         #0c0f1a;
  --surface:     rgba(255,255,255,0.03);
  --surface-hi:  rgba(255,255,255,0.06);
  --border:      rgba(255,255,255,0.07);
  --border-hi:   rgba(255,255,255,0.14);
  --t1:          #eef2ff;
  --t2:          #7c85a0;
  --t3:          #3d4459;
  --v:           #7c6fff;   /* violet */
  --v2:          #a78bfa;   /* lavender */
  --cy:          #22d3ee;   /* cyan */
  --pk:          #f472b6;   /* pink */
  --gn:          #10b981;   /* green */
  --glow-v:      rgba(124,111,255,0.4);
  --glow-cy:     rgba(34,211,238,0.3);
}

/* ─── hide chrome ─── */
[data-testid="stSidebar"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
footer { display: none !important; }

/* ─── base ─── */
.stApp {
  font-family: 'Inter', sans-serif !important;
  background: var(--bg) !important;
  color: var(--t1) !important;
  overflow-x: hidden;
}

.main .block-container {
  max-width: 1180px !important;
  padding: 0 2rem 6rem !important;
  position: relative; z-index: 1;
}

/* ════════════════════════════════════════
   AMBIENT LAYER  — fixed behind everything
   ════════════════════════════════════════ */
.rs-ambient {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  overflow: hidden;
}

/* big slow orbs */
.rs-orb {
  position: absolute;
  border-radius: 50%;
  filter: blur(80px);
  opacity: 0;
  animation: orbRise 1s ease forwards;
}
.rs-orb-1 {
  width: 55vw; height: 55vw;
  top: -20%; left: -15%;
  background: radial-gradient(circle, rgba(124,111,255,0.18), transparent 70%);
  animation: orbRise 1.2s ease forwards, orbDrift1 18s ease-in-out 1.2s infinite alternate;
}
.rs-orb-2 {
  width: 45vw; height: 45vw;
  bottom: -15%; right: -10%;
  background: radial-gradient(circle, rgba(34,211,238,0.14), transparent 70%);
  animation: orbRise 1.4s ease 0.3s forwards, orbDrift2 22s ease-in-out 1.4s infinite alternate;
}
.rs-orb-3 {
  width: 30vw; height: 30vw;
  top: 40%; left: 50%;
  background: radial-gradient(circle, rgba(244,114,182,0.10), transparent 70%);
  animation: orbRise 1.6s ease 0.6s forwards, orbDrift3 16s ease-in-out 1.6s infinite alternate;
}

@keyframes orbRise  { to { opacity: 1; } }
@keyframes orbDrift1 {
  0%   { transform: translate(0,    0)   scale(1);    }
  33%  { transform: translate(4vw,  5vh) scale(1.08); }
  66%  { transform: translate(-3vw, 8vh) scale(0.95); }
  100% { transform: translate(6vw, -3vh) scale(1.04); }
}
@keyframes orbDrift2 {
  0%   { transform: translate(0,    0)    scale(1);    }
  50%  { transform: translate(-5vw, -4vh) scale(1.06); }
  100% { transform: translate(3vw,  6vh)  scale(0.97); }
}
@keyframes orbDrift3 {
  0%   { transform: translate(0, 0)    scale(1);    }
  50%  { transform: translate(4vw, -6vh) scale(1.1); }
  100% { transform: translate(-4vw, 3vh) scale(0.93); }
}

/* floating particles */
.rs-particle {
  position: absolute;
  border-radius: 50%;
  animation: particleFloat linear infinite;
  opacity: 0;
}
.rs-particle:nth-child(1)  { width:3px;  height:3px;  left:12%;  background:var(--v);  animation-duration:9s;  animation-delay:0s;   }
.rs-particle:nth-child(2)  { width:2px;  height:2px;  left:28%;  background:var(--cy); animation-duration:12s; animation-delay:1.5s; }
.rs-particle:nth-child(3)  { width:4px;  height:4px;  left:45%;  background:var(--pk); animation-duration:8s;  animation-delay:3s;   }
.rs-particle:nth-child(4)  { width:2px;  height:2px;  left:62%;  background:var(--v2); animation-duration:14s; animation-delay:0.8s; }
.rs-particle:nth-child(5)  { width:3px;  height:3px;  left:78%;  background:var(--cy); animation-duration:10s; animation-delay:2.2s; }
.rs-particle:nth-child(6)  { width:2px;  height:2px;  left:90%;  background:var(--v);  animation-duration:11s; animation-delay:4s;   }
.rs-particle:nth-child(7)  { width:3px;  height:3px;  left:20%;  background:var(--gn); animation-duration:13s; animation-delay:1s;   }
.rs-particle:nth-child(8)  { width:2px;  height:2px;  left:55%;  background:var(--pk); animation-duration:9s;  animation-delay:5s;   }
.rs-particle:nth-child(9)  { width:4px;  height:4px;  left:35%;  background:var(--v2); animation-duration:15s; animation-delay:2s;   }
.rs-particle:nth-child(10) { width:2px;  height:2px;  left:70%;  background:var(--cy); animation-duration:10s; animation-delay:3.5s; }
.rs-particle:nth-child(11) { width:3px;  height:3px;  left:8%;   background:var(--pk); animation-duration:11s; animation-delay:6s;   }
.rs-particle:nth-child(12) { width:2px;  height:2px;  left:85%;  background:var(--v);  animation-duration:8s;  animation-delay:1.2s; }

@keyframes particleFloat {
  0%   { bottom: -10px; opacity: 0;   transform: translateX(0)     scale(1);   }
  10%  {                opacity: 0.8;                                           }
  90%  {                opacity: 0.5;                                           }
  100% { bottom: 105vh; opacity: 0;   transform: translateX(40px)  scale(0.6); }
}

/* waveform bars — decorative, fixed bottom-right */
.rs-wave {
  position: fixed;
  bottom: 2rem; right: 2.5rem;
  display: flex; align-items: flex-end; gap: 3px;
  opacity: 0.18;
  pointer-events: none; z-index: 0;
}
.rs-wave-bar {
  width: 3px; border-radius: 2px;
  background: linear-gradient(to top, var(--v), var(--cy));
  animation: waveBar 1.2s ease-in-out infinite alternate;
}
.rs-wave-bar:nth-child(1)  { height:10px; animation-delay:0.0s; }
.rs-wave-bar:nth-child(2)  { height:18px; animation-delay:0.1s; }
.rs-wave-bar:nth-child(3)  { height:28px; animation-delay:0.2s; }
.rs-wave-bar:nth-child(4)  { height:40px; animation-delay:0.3s; }
.rs-wave-bar:nth-child(5)  { height:30px; animation-delay:0.15s;}
.rs-wave-bar:nth-child(6)  { height:22px; animation-delay:0.25s;}
.rs-wave-bar:nth-child(7)  { height:34px; animation-delay:0.05s;}
.rs-wave-bar:nth-child(8)  { height:44px; animation-delay:0.35s;}
.rs-wave-bar:nth-child(9)  { height:30px; animation-delay:0.2s; }
.rs-wave-bar:nth-child(10) { height:20px; animation-delay:0.1s; }
.rs-wave-bar:nth-child(11) { height:12px; animation-delay:0.3s; }
.rs-wave-bar:nth-child(12) { height:8px;  animation-delay:0.0s; }

@keyframes waveBar {
  from { transform: scaleY(0.3); }
  to   { transform: scaleY(1.0); }
}

/* ════════════════════════════════
   NAVBAR
   ════════════════════════════════ */
.rs-nav {
  display: flex; align-items: center; justify-content: space-between;
  padding: 1.8rem 0 2.2rem;
  animation: slideDown 0.7s cubic-bezier(0.4,0,0.2,1) both;
}

@keyframes slideDown {
  from { opacity: 0; transform: translateY(-16px); }
  to   { opacity: 1; transform: translateY(0); }
}

.rs-logo {
  display: flex; align-items: center; gap: 0.8rem;
  text-decoration: none;
}

/* rocket mark — preserved exactly */
.rs-logo-mark {
  width: 42px; height: 42px;
  background: linear-gradient(135deg, var(--v), var(--v2));
  border-radius: 11px;
  display: grid; place-items: center;
  font-size: 1.25rem;
  position: relative;
  box-shadow: 0 0 0 0 var(--glow-v);
  animation: markPulse 3s ease-in-out infinite;
}
.rs-logo-mark::after {
  content: '';
  position: absolute; inset: -1px;
  border-radius: 12px;
  background: linear-gradient(135deg, var(--v), var(--cy));
  z-index: -1;
  opacity: 0;
  animation: markRing 3s ease-in-out infinite;
}

@keyframes markPulse {
  0%,100% { box-shadow: 0 0 20px rgba(124,111,255,0.4); }
  50%     { box-shadow: 0 0 40px rgba(124,111,255,0.7), 0 0 70px rgba(124,111,255,0.25); }
}
@keyframes markRing {
  0%,100% { opacity:0; transform:scale(1);   }
  50%     { opacity:0.6; transform:scale(1.15); }
}

.rs-logo-name {
  font-size: 1.15rem; font-weight: 800;
  background: linear-gradient(90deg, var(--t1) 30%, var(--v2));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  letter-spacing: -0.01em;
}
.rs-logo-sub { font-size: 0.75rem; color: var(--t3); margin-top: 1px; }

.rs-status {
  display: flex; align-items: center; gap: 0.45rem;
  background: rgba(16,185,129,0.08);
  border: 1px solid rgba(16,185,129,0.2);
  border-radius: 999px; padding: 0.32rem 0.9rem;
  font-size: 0.78rem; font-weight: 600; color: var(--gn);
  animation: slideDown 0.7s cubic-bezier(0.4,0,0.2,1) 0.1s both;
}
.rs-dot {
  width: 6px; height: 6px; border-radius: 50%; background: var(--gn);
  animation: dotBlink 2s ease-in-out infinite;
}
@keyframes dotBlink {
  0%,100% { opacity:1;   box-shadow: 0 0 6px var(--gn); }
  50%     { opacity:0.3; box-shadow: none; }
}

/* ════════════════════════════════
   HERO
   ════════════════════════════════ */
.rs-hero {
  display: grid;
  grid-template-columns: 1.1fr 0.9fr;
  gap: 2.5rem;
  align-items: center;
  margin-bottom: 3rem;
}

.rs-headline {
  animation: slideUp 0.8s cubic-bezier(0.4,0,0.2,1) 0.15s both;
}

@keyframes slideUp {
  from { opacity:0; transform:translateY(24px); }
  to   { opacity:1; transform:translateY(0); }
}

.rs-headline h1 {
  font-size: clamp(2.8rem, 4.8vw, 5rem);
  font-weight: 900; line-height: 1.02;
  letter-spacing: -0.04em;
  background: linear-gradient(135deg, var(--t1) 0%, var(--v2) 45%, var(--cy) 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-size: 300% 300%;
  animation: hueShift 7s ease infinite;
}
@keyframes hueShift {
  0%   { background-position: 0%   60%; }
  50%  { background-position: 100% 40%; }
  100% { background-position: 0%   60%; }
}

.rs-headline p {
  margin-top: 1.1rem;
  font-size: 1.05rem; color: var(--t2);
  line-height: 1.75; max-width: 440px;
}

/* ════════════════════════════════
   UPLOAD CARD
   ════════════════════════════════ */
.rs-upload-wrap {
  animation: slideUp 0.8s cubic-bezier(0.4,0,0.2,1) 0.25s both;
}

.rs-upload-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 1.6rem;
  position: relative;
  overflow: hidden;
  backdrop-filter: blur(24px);
  -webkit-backdrop-filter: blur(24px);
  box-shadow:
    0 0 0 1px rgba(124,111,255,0.06),
    0 20px 60px rgba(0,0,0,0.5),
    inset 0 1px 0 rgba(255,255,255,0.05);
  transition: border-color 0.35s, box-shadow 0.35s;
}
.rs-upload-card:hover {
  border-color: rgba(124,111,255,0.25);
  box-shadow:
    0 0 0 1px rgba(124,111,255,0.15),
    0 28px 80px rgba(0,0,0,0.6),
    0 0 60px rgba(124,111,255,0.08),
    inset 0 1px 0 rgba(255,255,255,0.07);
}

/* shimmer sweep on card */
.rs-upload-card::before {
  content: '';
  position: absolute;
  top: 0; left: -100%;
  width: 60%; height: 100%;
  background: linear-gradient(105deg, transparent 40%, rgba(255,255,255,0.04) 50%, transparent 60%);
  animation: shimmer 5s ease-in-out infinite;
  pointer-events: none;
}
@keyframes shimmer {
  0%   { left: -100%; }
  60%  { left: 160%; }
  100% { left: 160%; }
}

.rs-upload-header {
  display: flex; align-items: center; justify-content: space-between;
  margin-bottom: 1rem;
}
.rs-upload-title { font-size: 0.88rem; font-weight: 700; color: var(--t1); }
.rs-upload-fmts  { font-size: 0.72rem; color: var(--t3); letter-spacing: 0.04em; }

/* ── Streamlit uploader ── */
div[data-testid="stFileUploader"] section {
  border: 1px dashed rgba(124,111,255,0.3) !important;
  border-radius: 14px !important;
  background: rgba(124,111,255,0.03) !important;
  min-height: 120px !important;
  transition: border-color 0.25s, background 0.25s !important;
}
div[data-testid="stFileUploader"] section:hover {
  border-color: var(--v) !important;
  background: rgba(124,111,255,0.07) !important;
}
div[data-testid="stFileUploader"] section p,
div[data-testid="stFileUploader"] section span { color: var(--t2) !important; }
div[data-testid="stFileUploader"] button {
  background: var(--surface-hi) !important;
  border: 1px solid var(--border-hi) !important;
  color: var(--t1) !important;
  border-radius: 9px !important;
  font-weight: 600 !important;
  transition: all 0.2s !important;
}
div[data-testid="stFileUploader"] button:hover {
  background: rgba(124,111,255,0.18) !important;
  border-color: var(--v) !important;
}

/* audio player */
audio {
  width: 100%; border-radius: 10px;
  margin-top: 0.8rem;
  filter: invert(0.88) hue-rotate(180deg) brightness(0.9);
}

/* ── Analyze button ── */
.stButton > button {
  width: 100% !important;
  min-height: 3.1rem !important;
  margin-top: 0.75rem !important;
  background: linear-gradient(135deg, var(--v) 0%, var(--v2) 50%, var(--cy) 100%) !important;
  background-size: 200% 200% !important;
  border: none !important;
  border-radius: 13px !important;
  color: #fff !important;
  font-weight: 700 !important;
  font-size: 0.95rem !important;
  letter-spacing: 0.03em !important;
  box-shadow: 0 4px 24px rgba(124,111,255,0.4) !important;
  transition: transform 0.2s, box-shadow 0.2s !important;
  animation: btnGradient 4s ease infinite !important;
  position: relative !important;
  overflow: hidden !important;
}
@keyframes btnGradient {
  0%,100% { background-position: 0%   50%; }
  50%      { background-position: 100% 50%; }
}
.stButton > button:hover:not(:disabled) {
  transform: translateY(-2px) scale(1.01) !important;
  box-shadow: 0 10px 36px rgba(124,111,255,0.6) !important;
}
.stButton > button:active:not(:disabled) {
  transform: translateY(0) scale(0.99) !important;
}
.stButton > button:disabled {
  background: var(--surface) !important;
  box-shadow: none !important;
  color: var(--t3) !important;
}

/* ════════════════════════════════
   RESULTS
   ════════════════════════════════ */
.rs-results-grid {
  display: grid;
  grid-template-columns: 0.9fr 1.1fr;
  gap: 1.5rem;
  margin-bottom: 2rem;
}

/* genre card */
.rs-genre-card {
  background: linear-gradient(145deg,
    rgba(124,111,255,0.12) 0%,
    rgba(167,139,250,0.06) 60%,
    rgba(34,211,238,0.05) 100%);
  border: 1px solid rgba(124,111,255,0.22);
  border-radius: 20px;
  padding: 1.8rem;
  position: relative; overflow: hidden;
  backdrop-filter: blur(20px);
  box-shadow: 0 8px 40px rgba(0,0,0,0.35), 0 0 0 1px rgba(124,111,255,0.08);
  animation: cardPop 0.55s cubic-bezier(0.34,1.56,0.64,1) both;
}
.rs-genre-card::after {
  content: '';
  position: absolute; top: -50%; right: -30%;
  width: 200px; height: 200px;
  background: radial-gradient(circle, rgba(124,111,255,0.15), transparent 70%);
  animation: cardGlow 4s ease-in-out infinite alternate;
  pointer-events: none;
}
@keyframes cardGlow {
  from { transform: scale(1)   translate(0,   0);   }
  to   { transform: scale(1.3) translate(20px, 20px); }
}
@keyframes cardPop {
  from { opacity:0; transform: scale(0.92) translateY(16px); }
  to   { opacity:1; transform: scale(1)    translateY(0); }
}

.rs-genre-kicker {
  font-size: 0.68rem; font-weight: 700;
  letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--v2); margin-bottom: 0.65rem;
}
.rs-genre-icon {
  font-size: 2.4rem; display: block; margin-bottom: 0.5rem;
  animation: iconBounce 2.5s ease-in-out infinite;
}
@keyframes iconBounce {
  0%,100% { transform: translateY(0)    rotate(0deg);   }
  30%     { transform: translateY(-5px) rotate(-4deg);  }
  60%     { transform: translateY(-2px) rotate(3deg);   }
}
.rs-genre-name {
  font-size: clamp(2rem, 3.5vw, 3.2rem);
  font-weight: 900; line-height: 1; margin-bottom: 0.2rem;
  background: linear-gradient(135deg, var(--t1), var(--v2));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.rs-confidence {
  display: inline-flex; align-items: center; gap: 0.4rem;
  background: rgba(16,185,129,0.1);
  border: 1px solid rgba(16,185,129,0.22);
  border-radius: 999px; padding: 0.32rem 0.8rem;
  font-size: 0.82rem; font-weight: 700; color: var(--gn);
  margin-top: 0.8rem;
  animation: confPop 0.5s cubic-bezier(0.34,1.56,0.64,1) 0.3s both;
}
@keyframes confPop {
  from { opacity:0; transform:scale(0.7); }
  to   { opacity:1; transform:scale(1);   }
}

/* score card */
.rs-score-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 20px; padding: 1.6rem;
  backdrop-filter: blur(20px);
  box-shadow: 0 8px 40px rgba(0,0,0,0.3);
  animation: cardPop 0.55s cubic-bezier(0.34,1.56,0.64,1) 0.08s both;
}
.rs-score-title {
  font-size: 0.68rem; font-weight: 700;
  letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--t3); margin-bottom: 1.1rem;
}
.rs-score-row { margin-bottom: 0.8rem; }
.rs-score-label {
  display: flex; justify-content: space-between; align-items: center;
  margin-bottom: 0.28rem;
}
.rs-score-genre { font-size: 0.85rem; font-weight: 500; color: var(--t2); }
.rs-score-pct   { font-size: 0.8rem;  font-weight: 700; color: var(--t1); }
.rs-score-track {
  height: 4px; background: rgba(255,255,255,0.05);
  border-radius: 999px; overflow: hidden;
}
.rs-score-fill {
  height: 100%;
  background: linear-gradient(90deg, var(--v), var(--v2), var(--cy));
  border-radius: 999px;
  transform-origin: left;
  animation: barGrow 0.8s cubic-bezier(0.4,0,0.2,1) both;
}
@keyframes barGrow {
  from { transform: scaleX(0); opacity: 0; }
  to   { transform: scaleX(1); opacity: 1; }
}
.rs-score-row:nth-child(2)  .rs-score-fill { animation-delay:0.06s; }
.rs-score-row:nth-child(3)  .rs-score-fill { animation-delay:0.12s; }
.rs-score-row:nth-child(4)  .rs-score-fill { animation-delay:0.18s; }
.rs-score-row:nth-child(5)  .rs-score-fill { animation-delay:0.24s; }
.rs-score-row:nth-child(6)  .rs-score-fill { animation-delay:0.30s; }
.rs-score-row:nth-child(7)  .rs-score-fill { animation-delay:0.36s; }
.rs-score-row:nth-child(8)  .rs-score-fill { animation-delay:0.42s; }

[data-testid="stProgress"] { display: none !important; }

/* ════════════════════════════════
   SIMILAR SONGS
   ════════════════════════════════ */
.rs-similar-header {
  font-size: 0.68rem; font-weight: 700;
  letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--t3); margin: 0.5rem 0 1rem;
}

.rs-songs-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 0.75rem;
}

.rs-song-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px; padding: 1rem 1.1rem;
  display: flex; align-items: center; gap: 0.9rem;
  position: relative; overflow: hidden;
  backdrop-filter: blur(12px);
  transition: border-color 0.25s, background 0.25s, transform 0.25s, box-shadow 0.25s;
  animation: cardPop 0.5s cubic-bezier(0.34,1.56,0.64,1) both;
}
.rs-song-card::before {
  content: '';
  position: absolute; inset: 0;
  background: linear-gradient(135deg, rgba(124,111,255,0.06), transparent);
  opacity: 0; transition: opacity 0.25s;
  border-radius: 16px;
}
.rs-song-card:hover {
  border-color: rgba(124,111,255,0.3);
  background: var(--surface-hi);
  transform: translateY(-3px);
  box-shadow: 0 12px 30px rgba(0,0,0,0.4), 0 0 20px rgba(124,111,255,0.1);
}
.rs-song-card:hover::before { opacity: 1; }

.rs-song-card:nth-child(1) { animation-delay:0.05s; }
.rs-song-card:nth-child(2) { animation-delay:0.10s; }
.rs-song-card:nth-child(3) { animation-delay:0.15s; }
.rs-song-card:nth-child(4) { animation-delay:0.20s; }
.rs-song-card:nth-child(5) { animation-delay:0.25s; }
.rs-song-card:nth-child(6) { animation-delay:0.30s; }

.rs-song-icon {
  width: 40px; height: 40px; flex-shrink: 0;
  background: linear-gradient(135deg, rgba(124,111,255,0.2), rgba(34,211,238,0.1));
  border: 1px solid rgba(124,111,255,0.2);
  border-radius: 11px; display: grid; place-items: center;
  font-size: 1.15rem;
  transition: transform 0.25s;
}
.rs-song-card:hover .rs-song-icon { transform: scale(1.1) rotate(-4deg); }

.rs-song-info { flex: 1; min-width: 0; }
.rs-song-name {
  font-size: 0.88rem; font-weight: 600; color: var(--t1);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.rs-song-genre { font-size: 0.73rem; color: var(--t3); margin-top: 0.15rem; }

.rs-match-badge {
  flex-shrink: 0; text-align: center;
  background: rgba(124,111,255,0.1);
  border: 1px solid rgba(124,111,255,0.18);
  border-radius: 10px; padding: 0.3rem 0.6rem;
  transition: background 0.25s, border-color 0.25s;
}
.rs-song-card:hover .rs-match-badge {
  background: rgba(124,111,255,0.2);
  border-color: rgba(124,111,255,0.35);
}
.rs-match-pct { font-size: 1rem; font-weight: 800; color: var(--t1); display: block; }
.rs-match-lbl { font-size: 0.62rem; color: var(--t3); text-transform: uppercase; letter-spacing: 0.08em; }

/* ── misc overrides ── */
[data-testid="stSpinner"] p { color: var(--t2) !important; }
[data-testid="stMetricValue"] { color: var(--t1) !important; }
[data-testid="stMetricLabel"] { color: var(--t2) !important; }
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface) !important;
  border-color: var(--border) !important;
  border-radius: 16px !important;
}
.stApp p, .stApp span, .stApp label, .stApp div { color: inherit; }

/* ── scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 3px; }

/* ── responsive ── */
@media (max-width: 860px) {
  .rs-hero, .rs-results-grid { grid-template-columns: 1fr; }
  .rs-headline h1 { font-size: 2.6rem; }
  .rs-songs-grid { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)


# ── ambient layer (orbs + particles + waveform) ────────────────────────────
st.markdown("""
<div class="rs-ambient">
  <div class="rs-orb rs-orb-1"></div>
  <div class="rs-orb rs-orb-2"></div>
  <div class="rs-orb rs-orb-3"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
  <div class="rs-particle"></div>
</div>
<div class="rs-wave">
  <div class="rs-wave-bar"></div><div class="rs-wave-bar"></div>
  <div class="rs-wave-bar"></div><div class="rs-wave-bar"></div>
  <div class="rs-wave-bar"></div><div class="rs-wave-bar"></div>
  <div class="rs-wave-bar"></div><div class="rs-wave-bar"></div>
  <div class="rs-wave-bar"></div><div class="rs-wave-bar"></div>
  <div class="rs-wave-bar"></div><div class="rs-wave-bar"></div>
</div>
""", unsafe_allow_html=True)


# ── engine ─────────────────────────────────────────────────────────────────
with st.spinner("Launching Rocketship..."):
    artifact = prepare_engine()


# ── navbar ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="rs-nav">
  <div class="rs-logo">
    <div class="rs-logo-mark">🚀</div>
    <div>
      <div class="rs-logo-name">Rocketship</div>
      <div class="rs-logo-sub">Audio intelligence</div>
    </div>
  </div>
  <div class="rs-status">
    <span class="rs-dot"></span>
    Engine online
  </div>
</div>
""", unsafe_allow_html=True)


# ── hero ───────────────────────────────────────────────────────────────────
left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.markdown("""
    <div class="rs-headline">
      <h1>Drop a track.<br>Read the signal.</h1>
      <p>Rocketship fingerprints your audio and scores the genre fit across 4 categories — Country, Folk, Pop, and Rock — instantly.</p>
    </div>
    """, unsafe_allow_html=True)

with right:
    st.markdown("""
    <div class="rs-upload-wrap">
      <div class="rs-upload-card">
        <div class="rs-upload-header">
          <span class="rs-upload-title">Audio upload</span>
          <span class="rs-upload-fmts">WAV · MP3 · FLAC · OGG · M4A</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_song = st.file_uploader(
        "Upload audio",
        type=SUPPORTED_TYPES,
        accept_multiple_files=False,
        label_visibility="collapsed",
    )

    if uploaded_song is not None:
        st.audio(uploaded_song)

    analyze = st.button("⚡ Analyze track", type="primary", disabled=uploaded_song is None)


# ── session state ──────────────────────────────────────────────────────────
if uploaded_song is None:
    st.session_state.file_id = None
    st.session_state.prediction = None
else:
    file_id = f"{uploaded_song.name}:{uploaded_song.size}"
    if st.session_state.get("file_id") != file_id:
        st.session_state.file_id = file_id
        st.session_state.prediction = None

if analyze and uploaded_song is not None:
    with st.spinner("Analyzing audio fingerprint..."):
        prediction = predict_upload(uploaded_song, artifact=artifact)
    st.session_state.prediction = prediction

prediction = st.session_state.get("prediction")


# ── results ────────────────────────────────────────────────────────────────
if prediction is not None:
    genre_key  = prediction["predicted_genre"]
    genre_name = display_genre(genre_key)
    confidence = float(prediction["confidence"])
    icon       = genre_icon(genre_key)

    # Build score bars — show all genre scores (sorted by probability)
    bars = ""
    for item in prediction["scores"]:
        score  = max(0.0, min(float(item["score"]), 1.0))
        g_name = display_genre(item["genre"])
        width  = f"{score * 100:.1f}%"
        bars += (
            f'<div class="rs-score-row">'
            f'<div class="rs-score-label">'
            f'<span class="rs-score-genre">{g_name}</span>'
            f'<span class="rs-score-pct">{score:.1%}</span>'
            f'</div>'
            f'<div class="rs-score-track">'
            f'<div class="rs-score-fill" style="width:{width}"></div>'
            f'</div>'
            f'</div>'
        )

    # Render results — genre card + probability breakdown only
    st.markdown(
        f'<div class="rs-results-grid">'
        f'  <div class="rs-genre-card">'
        f'    <p class="rs-genre-kicker">Predicted genre</p>'
        f'    <span class="rs-genre-icon">{icon}</span>'
        f'    <p class="rs-genre-name">{genre_name}</p>'
        f'    <div class="rs-confidence">✓&nbsp;{confidence:.1%} confidence</div>'
        f'  </div>'
        f'  <div class="rs-score-card">'
        f'    <p class="rs-score-title">Genre probability breakdown</p>'
        f'    {bars}'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )
