from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from rocketship.config import (
    DATASET_DIR,
    GENRE_DISPLAY_NAMES,
    SAMPLE_RATE,
    SEED_DATASET_VERSION,
    SEED_TRACK_SECONDS,
    SEED_TRACKS_PER_GENRE,
)
from rocketship.dataset import discover_tracks


SEED_MARKER = ".rocketship_seed_version"

TITLE_PREFIXES = [
    "Midnight",
    "Velvet",
    "Golden",
    "Neon",
    "Silver",
    "Crimson",
    "Electric",
    "Blue",
    "Amber",
    "Shadow",
    "City",
    "Open",
    "Solar",
    "Afterglow",
    "Northern",
]

TITLE_NOUNS = [
    "Signal",
    "Runway",
    "Pulse",
    "Harbor",
    "Cascade",
    "Reverie",
    "Parade",
    "Circuit",
    "Horizon",
    "Station",
    "Drive",
    "Drift",
    "Lantern",
    "Archive",
    "Compass",
]

TITLE_SUFFIXES = [
    "Session",
    "Take",
    "Cut",
    "Sketch",
    "Suite",
    "Version",
    "Mix",
    "Line",
    "Room",
    "Theme",
]


def _sine(freq: float, t: np.ndarray, amplitude: float = 1.0) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * freq * t)


def _square(freq: float, t: np.ndarray, amplitude: float = 1.0) -> np.ndarray:
    return amplitude * np.sign(np.sin(2 * np.pi * freq * t))


def _saw(freq: float, t: np.ndarray, amplitude: float = 1.0) -> np.ndarray:
    phase = (freq * t) % 1.0
    return amplitude * (2.0 * phase - 1.0)


def _pulse_train(t: np.ndarray, bpm: float, width: float = 0.055) -> np.ndarray:
    beat = 60.0 / bpm
    phase = np.mod(t, beat)
    return np.exp(-phase / width)


def _hat_pattern(t: np.ndarray, bpm: float, rng: np.random.Generator) -> np.ndarray:
    beat = 60.0 / bpm / 2.0
    phase = np.mod(t, beat)
    hits = np.exp(-phase / 0.018)
    return hits * rng.normal(0.0, 0.18, size=t.shape)


def _noise_hit(t: np.ndarray, bpm: float, rng: np.random.Generator, width: float = 0.03) -> np.ndarray:
    return _pulse_train(t, bpm, width) * rng.normal(0.0, 0.2, size=t.shape)


def _pluck(freq: float, t: np.ndarray, start: float, duration: float, amplitude: float) -> np.ndarray:
    local = t - start
    active = (local >= 0) & (local < duration)
    envelope = np.zeros_like(t)
    envelope[active] = np.exp(-local[active] * 5.0)
    tone = _sine(freq, t, amplitude) + _sine(freq * 2.01, t, amplitude * 0.35)
    return tone * envelope


def _chord(freqs: list[float], t: np.ndarray, amplitude: float) -> np.ndarray:
    audio = np.zeros_like(t)
    for index, freq in enumerate(freqs):
        audio += _sine(freq, t, amplitude / (index + 1))
    return audio


def _normalize(audio: np.ndarray) -> np.ndarray:
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    peak = np.max(np.abs(audio))
    if peak < 1e-8:
        return audio
    return (audio / peak * 0.86).astype(np.float32)


def _write(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, _normalize(audio), SAMPLE_RATE)


def _rock(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: hard rock, classic rock, grunge, indie, arena
    if variant >= 150:
        return _indie_rock_variant(t, rng, variant - 150)

    sub = variant % 5
    bpm = [115, 122, 108, 130, 140][sub] + rng.integers(0, 12)
    root = [82.41, 73.42, 92.5, 110.0, 87.31][sub] * (1 + rng.uniform(-0.04, 0.05))
    distortion = [3.5, 2.8, 5.0, 2.2, 4.2][sub]
    power = _square(root, t, 0.42) + _square(root * 1.498, t, 0.26) + _square(root * 2.0, t, 0.12)
    bass = _sine(root / 2, t, 0.28) + _sine(root / 4, t, 0.10)
    kick = _pulse_train(t, bpm, 0.055) * (_sine(55 + sub * 4, t, 0.6) + _sine(80, t, 0.2))
    snare = _pulse_train(t + (60 / bpm) * 0.5, bpm, 0.03) * rng.normal(0, 0.28, t.shape)
    hats = _hat_pattern(t, bpm * 2, rng) * 0.35
    crash = _noise_hit(t, bpm / 4, rng, 0.08) * 0.18
    return np.tanh((power + bass) * distortion) + kick + snare + hats + crash


def _indie_rock_variant(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: jangle, garage, post-punk, dream rock, lo-fi
    sub = variant % 5
    bpm = [118, 132, 126, 104, 112][sub] + rng.integers(0, 10)
    root = [110.0, 98.0, 123.47, 146.83, 116.54][sub] * (1 + rng.uniform(-0.025, 0.025))
    beat = 60 / bpm
    chord_ratios = [
        [1.0, 1.189, 1.498, 1.782],
        [1.0, 1.25, 1.498, 2.0],
        [1.0, 1.122, 1.498, 1.667],
        [1.0, 1.189, 1.414, 1.782],
        [1.0, 1.26, 1.587, 1.888],
    ][sub]
    clean_chords = _chord([root * ratio for ratio in chord_ratios], t, 0.19)
    tremolo = 0.65 + 0.35 * np.sin(2 * np.pi * [4.5, 5.5, 6.0, 3.2, 4.0][sub] * t)
    jangle = (_saw(root * 2, t, 0.12) + _saw(root * 3, t, 0.08)) * tremolo
    riff = np.zeros_like(t)
    riff_steps = [16, 18, 14, 12, 15][sub]
    for step in range(riff_steps):
        start = step * SEED_TRACK_SECONDS / riff_steps
        ratio = chord_ratios[step % len(chord_ratios)] * [1.0, 1.125, 1.25, 1.5][step % 4]
        riff += _pluck(root * ratio, t, start, 0.28 + rng.random() * 0.22, 0.12)
    bass = _sine(root / 2, t, 0.24) * (0.55 + 0.45 * _pulse_train(t, bpm / 2, 0.16))
    kick = _pulse_train(t, bpm, 0.048) * (_sine(58 + sub * 3, t, 0.34) + _sine(85, t, 0.10))
    snare = _noise_hit(t + beat * 0.5, bpm, rng, 0.024) * 0.72
    tambourine = _hat_pattern(t + beat * 0.25, bpm * 2, rng) * 0.22
    room = rng.normal(0, 0.009 + sub * 0.001, t.shape)
    return clean_chords + jangle + riff + bass + kick + snare + tambourine + room


def _classical(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: baroque, romantic, chamber, orchestral, solo piano
    sub = variant % 5
    base_freqs = [
        [196.0, 220.0, 246.94, 261.63, 293.66, 329.63],  # baroque
        [130.81, 146.83, 164.81, 174.61, 196.0, 220.0],  # romantic
        [261.63, 293.66, 329.63, 349.23, 392.0, 440.0],  # chamber
        [98.0, 110.0, 123.47, 130.81, 146.83, 164.81],   # orchestral
        [220.0, 246.94, 261.63, 293.66, 329.63, 369.99], # solo
    ]
    base = base_freqs[sub][variant % len(base_freqs[sub])]
    intervals = [1.0, 1.125, 1.25, 1.333, 1.5, 1.667, 2.0]
    audio = _chord([base * iv for iv in intervals[:4]], t, 0.30)
    steps = 12 + sub
    for step in range(steps):
        start = step * SEED_TRACK_SECONDS / steps
        freq = base * intervals[step % len(intervals)] * (1 + rng.uniform(-0.005, 0.005))
        dur = 0.6 + rng.random() * 0.6
        audio += _pluck(freq, t, start, dur, 0.16 + rng.random() * 0.08)
    # Dynamics envelope
    dynamics = 0.5 + 0.5 * np.sin(2 * np.pi * (0.08 + rng.random() * 0.06) * t)
    audio *= dynamics
    return audio + rng.normal(0, 0.004, t.shape)


def _pop(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: synth pop, teen pop, dance pop, electropop, indie pop
    if variant >= 150:
        return _indie_pop_variant(t, rng, variant - 150)

    sub = variant % 5
    bpm = [100, 92, 118, 126, 88][sub] + rng.integers(0, 10)
    root = [130.81, 116.54, 146.83, 138.59, 123.47][sub] * (1 + rng.uniform(-0.02, 0.03))
    chord_ratios = [
        [1.0, 1.26, 1.498, 1.682],  # major
        [1.0, 1.189, 1.498, 1.782], # minor
        [1.0, 1.26, 1.498, 2.0],    # major+oct
        [1.0, 1.26, 1.498, 1.587],  # dominant
        [1.0, 1.189, 1.414, 1.682], # sus
    ]
    chords = _chord([root * r for r in chord_ratios[sub]], t, 0.26)
    vibrato = 1 + 0.06 * np.sin(2 * np.pi * 5.5 * t)
    lead = _sine(root * 4 * vibrato, t, 0.16) + _sine(root * 3, t, 0.08)
    kick = _pulse_train(t, bpm, 0.05) * (_sine(62, t, 0.5) + _sine(90, t, 0.18))
    clap = _pulse_train(t + (60 / bpm) * 0.5, bpm, 0.028) * rng.normal(0, 0.2, t.shape)
    hats = _hat_pattern(t, bpm * 2, rng) * 0.45
    return chords + lead + kick + clap + hats


def _indie_pop_variant(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: bedroom pop, twee, dream pop, synth indie, lo-fi pop
    sub = variant % 5
    bpm = [88, 104, 96, 112, 82][sub] + rng.integers(0, 8)
    root = [123.47, 138.59, 146.83, 130.81, 116.54][sub] * (1 + rng.uniform(-0.018, 0.018))
    beat = 60 / bpm
    chord_ratios = [
        [1.0, 1.189, 1.498, 1.782],
        [1.0, 1.26, 1.498, 1.682],
        [1.0, 1.189, 1.414, 1.682],
        [1.0, 1.25, 1.498, 1.888],
        [1.0, 1.122, 1.498, 1.78],
    ][sub]
    pad = _chord([root * ratio for ratio in chord_ratios], t, 0.20)
    shimmer_lfo = 0.55 + 0.45 * np.sin(2 * np.pi * [0.18, 0.22, 0.16, 0.25, 0.14][sub] * t)
    bells = _sine(root * 5 * (1 + 0.012 * np.sin(2 * np.pi * 6.2 * t)), t, 0.08)
    bells += _sine(root * 6, t, 0.045)
    arps = np.zeros_like(t)
    arp_steps = [12, 14, 16, 15, 10][sub]
    for step in range(arp_steps):
        start = step * SEED_TRACK_SECONDS / arp_steps
        freq = root * chord_ratios[step % len(chord_ratios)] * [2.0, 2.5, 3.0][step % 3]
        arps += _pluck(freq, t, start, 0.24 + rng.random() * 0.24, 0.09)
    soft_kick = _pulse_train(t, bpm, 0.06) * (_sine(54 + sub * 4, t, 0.28) + _sine(78, t, 0.08))
    clap = _noise_hit(t + beat * 0.5, bpm, rng, 0.026) * 0.42
    shaker = _hat_pattern(t + beat * 0.25, bpm * 2, rng) * 0.18
    tape = rng.normal(0, 0.010, t.shape) + _sine(65 + sub * 3, t, 0.018)
    return pad * shimmer_lfo + bells + arps + soft_kick + clap + shaker + tape


def _hip_hop_rap(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: trap, boom bap, lo-fi, drill, old school
    sub = variant % 5
    bpm = [140, 90, 75, 145, 95][sub] + rng.integers(0, 8)
    bass_freq = [41.2, 49.0, 55.0, 36.7, 43.65][sub] * (1 + rng.uniform(-0.04, 0.04))
    sub_bass = _sine(bass_freq, t, 0.65) * (0.45 + 0.55 * _pulse_train(t, bpm, 0.14))
    mid_bass = _sine(bass_freq * 2, t, 0.22) * (0.5 + 0.5 * _pulse_train(t, bpm / 2, 0.1))
    kick_freq = [50, 58, 52, 48, 55][sub]
    kick = _pulse_train(t, bpm, 0.065) * (_sine(kick_freq, t, 0.6) + _sine(kick_freq * 1.5, t, 0.2))
    hats_mult = [4, 2, 1, 4, 2][sub]
    hats = _hat_pattern(t, bpm * hats_mult, rng) * [0.5, 0.3, 0.2, 0.6, 0.35][sub]
    stab_freq = 220 + (variant % 7) * 30
    stab = _square(stab_freq, t, 0.06) * _pulse_train(t + 0.22, bpm / 2, 0.07)
    return sub_bass + mid_bass + kick + hats + stab


def _jazz(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: bebop, swing, cool, fusion, modal
    sub = variant % 5
    bpm = [200, 130, 110, 160, 120][sub] + rng.integers(0, 20)
    root = [110.0, 123.47, 138.59, 103.83, 116.54][sub] * (1 + rng.uniform(-0.02, 0.02))
    # Extended chords (7ths, 9ths) — jazz signature
    ninth_ratios = [1.0, 1.122, 1.25, 1.414, 1.498, 1.587, 1.78, 2.0, 2.25]
    seventh = _chord([root * ninth_ratios[i] for i in [0, 2, 4, 6]], t, 0.22)
    ninth   = _chord([root * ninth_ratios[i] for i in [0, 2, 4, 6, 8]], t, 0.10)
    swing_offset = 0.035 * np.sin(2 * np.pi * (bpm / 60) * 0.67 * t)
    swing = _pulse_train(t + swing_offset, bpm, 0.08)
    walking = np.zeros_like(t)
    steps = 14 + sub
    for step in range(steps):
        start = step * SEED_TRACK_SECONDS / steps
        walking += _pluck(root / 2 * ninth_ratios[step % 5], t, start, 0.38, 0.20)
    ride = _hat_pattern(t, bpm * 1.5, rng) * 0.50
    brush = rng.normal(0, 0.03, t.shape) * _pulse_train(t, bpm, 0.15)
    return (seventh + ninth) * (0.6 + 0.4 * swing) + walking + ride + brush


def _country(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    sub = variant % 5
    bpm = [90, 140, 96, 106, 84][sub] + rng.integers(0, 10)
    root = [146.83, 164.81, 138.59, 130.81, 123.47][sub] * (1 + rng.uniform(-0.025, 0.025))
    audio = np.zeros_like(t)
    pick_steps = [16, 16, 16, 16, 14][sub]
    for step in range(pick_steps):
        start = step * SEED_TRACK_SECONDS / pick_steps
        freq_mult = [1.0, 1.125, 1.25, 1.333, 1.5, 1.667][step % 6]
        audio += _pluck(root * freq_mult, t, start, 0.45 + rng.random() * 0.3, 0.22)
    twang = _saw(root * 2.0, t, 0.14) * (0.5 + 0.5 * _pulse_train(t, bpm, 0.10))
    steel = _sine(root * 1.5, t, 0.10) * (0.4 + 0.6 * np.sin(2 * np.pi * 6.0 * t))
    bass = _sine(root / 2, t, 0.24) + _sine(root / 4, t, 0.08)
    kick = _pulse_train(t, bpm, 0.05) * _sine(55, t, 0.38)
    snare = _noise_hit(t + (60 / bpm) * 0.5, bpm, rng, 0.03) * 0.8
    return audio + twang + steel + bass + kick + snare + rng.normal(0, 0.005, t.shape)


def _electronic(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: ambient, techno, house, trance, industrial
    sub = variant % 5
    bpm = [60, 135, 124, 138, 150][sub] + rng.integers(0, 10)
    root = [110.0, 138.59, 130.81, 146.83, 116.54][sub] * (1 + rng.uniform(-0.02, 0.03))
    # Arpeggio
    arp_rates = [2, 8, 6, 8, 4][sub]
    arp = _saw(root * (1 + 0.5 * ((np.floor(t * arp_rates) % 4) / 4)), t, 0.20)
    pad = _chord([root, root * 1.5, root * 2.0, root * 2.5], t, 0.15)
    # LFO modulation
    lfo = 0.6 + 0.4 * np.sin(2 * np.pi * [0.1, 2.0, 1.5, 0.5, 0.3][sub] * t)
    kick = _pulse_train(t, bpm, 0.045) * (_sine(50 + sub * 5, t, 0.58) + _sine(80, t, 0.18))
    hats = _hat_pattern(t, bpm * [1, 2, 2, 4, 2][sub], rng)
    noise_sweep = rng.normal(0, 0.04, t.shape) * np.exp(-t % (60 / bpm) * 8)
    return (arp + pad) * lfo + kick + hats + noise_sweep


def _blues(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: delta, chicago, texas, jump, slow
    sub = variant % 5
    bpm = [68, 108, 120, 152, 56][sub] + rng.integers(0, 10)
    root = [98.0, 92.5, 103.83, 116.54, 87.31][sub] * (1 + rng.uniform(-0.025, 0.025))
    # Blues scale: root, b3, 4, b5, 5, b7
    blues_scale = [1.0, 1.189, 1.333, 1.414, 1.498, 1.782]
    shuffle_offset = 0.045 * np.sin(2 * np.pi * (bpm / 60) * 0.33 * t)
    shuffle = _pulse_train(t + shuffle_offset, bpm, 0.12)
    chord = _chord([root * blues_scale[i] for i in [0, 2, 4, 5]], t, 0.24)
    lead = np.zeros_like(t)
    n_licks = 10 + sub
    for step in range(n_licks):
        start = step * SEED_TRACK_SECONDS / n_licks
        freq = root * blues_scale[step % len(blues_scale)]
        lead += _pluck(freq, t, start, 0.55 + rng.random() * 0.4, 0.22)
    slide = _saw(root * 1.5, t, 0.08) * np.sin(2 * np.pi * 5.8 * t) * 0.12  # slide guitar
    bass = _sine(root / 2, t, 0.20)
    return chord * (0.45 + 0.55 * shuffle) + lead + slide + bass + rng.normal(0, 0.007, t.shape)


def _reggae(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: roots, dancehall, ska, dub, rocksteady
    sub = variant % 5
    bpm = [72, 96, 160, 70, 80][sub] + rng.integers(0, 8)
    root = [82.41, 73.42, 87.31, 77.78, 92.5][sub] * (1 + rng.uniform(-0.02, 0.02))
    beat = 60 / bpm
    # Iconic reggae offbeat skank
    offbeat = _pulse_train(t + beat * 0.5, bpm, [0.055, 0.04, 0.03, 0.07, 0.05][sub])
    skank = (_square(root * 4, t, 0.16) + _square(root * 5, t, 0.08)) * offbeat
    bass = _sine(root, t, 0.44) * (0.55 + 0.45 * _pulse_train(t, bpm / 2, 0.18))
    sub_bass = _sine(root / 2, t, 0.18)
    rim = _noise_hit(t + beat * 0.75, bpm, rng, 0.022)
    kick = _pulse_train(t, bpm, 0.06) * _sine(56, t, 0.35) * [0.8, 1.0, 1.0, 0.5, 0.9][sub]
    # Dub echo effect
    echo = np.roll(skank, int(SAMPLE_RATE * beat * 0.25)) * 0.22
    return bass + sub_bass + skank + echo + rim + kick


def _metal(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: heavy metal, death metal, thrash, black metal, doom
    sub = variant % 5
    bpm = [120, 180, 200, 160, 60][sub] + rng.integers(0, 20)
    root = [61.74, 55.0, 73.42, 65.41, 46.25][sub] * (1 + rng.uniform(-0.02, 0.02))
    distort = [5.5, 8.0, 6.5, 7.0, 4.0][sub]
    # Palm-muted chug
    palm_mute = _pulse_train(t, bpm * [2, 4, 4, 2, 1][sub], 0.025)
    guitars = np.tanh(
        (_square(root, t, 0.55) + _square(root * 1.498, t, 0.35) + _square(root * 0.667, t, 0.20)) * distort
    ) * (0.5 + 0.5 * palm_mute)
    # Double bass kick
    kick_mult = [2, 4, 4, 3, 1][sub]
    double_kick = _pulse_train(t, bpm * kick_mult, 0.032) * (_sine(48 + sub * 4, t, 0.5) + _sine(70, t, 0.18))
    snare = _noise_hit(t + (60 / bpm) * 0.5, bpm, rng, 0.022)
    cymbal = _hat_pattern(t, bpm * 2, rng) * [0.3, 0.5, 0.6, 0.4, 0.2][sub]
    return guitars + double_kick + snare + cymbal


def _disco(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: classic disco, nu-disco, italo, funky, hi-nrg
    sub = variant % 5
    bpm = [112, 120, 130, 108, 140][sub] + rng.integers(0, 8)
    root = [110.0, 116.54, 123.47, 103.83, 130.81][sub] * (1 + rng.uniform(-0.02, 0.02))
    # Four-on-the-floor kick
    kick = _pulse_train(t, bpm, 0.048) * (_sine(56 + sub * 3, t, 0.52) + _sine(85, t, 0.2))
    # Offbeat hi-hat
    hats = _hat_pattern(t + (60 / bpm) * 0.5, bpm * 2, rng) * 0.5
    # Funky bass
    bass_rhythm = 0.5 + 0.5 * _pulse_train(t, bpm, 0.14)
    bass = (_sine(root, t, 0.32) + _sine(root * 2, t, 0.12)) * bass_rhythm
    # String stabs
    strings = _chord([root * 2, root * 2.5, root * 3, root * 4], t, 0.18) * _pulse_train(t + 0.06, bpm * 2, 0.04)
    # Wah guitar
    wah_freq = root * 4 * (1 + 0.3 * np.sin(2 * np.pi * 3.5 * t))
    wah = _sine(wah_freq, t, 0.08) * _pulse_train(t + 0.12, bpm * 2, 0.05)
    return kick + hats + bass + strings + wah


def _folk(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: acoustic, celtic, americana, singer-songwriter, world
    sub = variant % 5
    root = [164.81, 146.83, 138.59, 174.61, 155.56][sub] * (1 + rng.uniform(-0.025, 0.025))
    # Fingerpicking pattern — no drums, purely acoustic
    audio = np.zeros_like(t)
    pick_steps = [16, 16, 14, 14, 16][sub]
    string_ratios = [1.0, 1.125, 1.25, 1.333, 1.5, 1.667, 2.0]
    for step in range(pick_steps):
        start = step * SEED_TRACK_SECONDS / pick_steps
        freq = root * string_ratios[step % len(string_ratios)]
        audio += _pluck(freq, t, start, 0.5 + rng.random() * 0.4, 0.20 + rng.random() * 0.06)
    # Drone / open string
    drone = _sine(root / 2, t, 0.14) + _sine(root / 4, t, 0.06)
    # Breath noise
    breath = rng.normal(0, 0.008, t.shape)
    # Celtic ornament (trill)
    if sub == 1:
        trill_freq = root * 1.5 * (1 + 0.015 * np.sign(np.sin(2 * np.pi * 8 * t)))
        audio += _sine(trill_freq, t, 0.06)
    return audio + drone + breath


def _r_and_b(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: neo soul, contemporary, 90s, quiet storm, alternative
    sub = variant % 5
    bpm = [72, 84, 92, 65, 96][sub] + rng.integers(0, 10)
    root = [103.83, 116.54, 110.0, 98.0, 123.47][sub] * (1 + rng.uniform(-0.02, 0.02))
    # Lush chord voicings
    chord_ratios = [1.0, 1.189, 1.25, 1.498, 1.587, 1.78, 1.888]
    keys = _chord([root * chord_ratios[i] for i in [0, 2, 3, 5, 6]], t, 0.22)
    sub_bass = _sine(root / 2, t, 0.36) * (0.55 + 0.45 * _pulse_train(t, bpm, 0.20))
    sub_bass2 = _sine(root / 4, t, 0.12)
    snap = _noise_hit(t + (60 / bpm) * 0.5, bpm, rng, 0.016) * 0.9
    ghost = _noise_hit(t + (60 / bpm) * 0.25, bpm * 2, rng, 0.010) * 0.4
    # Melisma-style lead
    vibrato = 1 + 0.04 * np.sin(2 * np.pi * 5.2 * t)
    lead = _sine(root * 3 * vibrato, t, 0.10) * (0.3 + 0.7 * _pulse_train(t + 0.15, bpm / 2, 0.25))
    return keys + sub_bass + sub_bass2 + snap + ghost + lead


def _soul(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: classic soul, Motown, Memphis, Philadelphia, gospel
    sub = variant % 5
    bpm = [80, 88, 76, 92, 72][sub] + rng.integers(0, 10)
    root = [123.47, 116.54, 130.81, 110.0, 138.59][sub] * (1 + rng.uniform(-0.02, 0.02))
    # Hammond organ simulation — characteristic of soul
    drawbar = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
    organ = np.zeros_like(t)
    for d in drawbar[:5]:
        organ += _sine(root * d, t, 0.08 / d)
    organ *= 0.65 + 0.35 * np.sin(2 * np.pi * [6.1, 5.8, 6.3, 5.5, 6.0][sub] * t)  # Leslie rotary
    bass = _sine(root / 2, t, 0.28) + _sine(root / 4, t, 0.10)
    clap = _noise_hit(t + (60 / bpm) * 0.5, bpm, rng, 0.032) * 1.0
    kick = _pulse_train(t, bpm, 0.055) * _sine(58, t, 0.40)
    hats = _hat_pattern(t, bpm * 2, rng) * 0.28
    # Backup vocal hums
    hum = _sine(root * 2, t, 0.06) * (0.4 + 0.6 * _pulse_train(t, bpm / 2, 0.20))
    return organ + bass + clap + kick + hats + hum


def _funk(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: classic funk, P-funk, go-go, new jack, neo funk
    sub = variant % 5
    bpm = [98, 112, 104, 96, 108][sub] + rng.integers(0, 10)
    root = [92.5, 82.41, 87.31, 98.0, 103.83][sub] * (1 + rng.uniform(-0.025, 0.025))
    # Syncopated 16th-note bass pattern
    pattern_freq = bpm / 60 * 4
    bass_gate = (np.sin(2 * np.pi * pattern_freq * t + [0, 0.5, 1.0, 1.5, 0.25][sub]) > 0.1).astype(float)
    bass = (_square(root, t, 0.30) + _sine(root, t, 0.18)) * bass_gate
    # Rhythm guitar stabs
    guitar = (_square(root * 4, t, 0.10) + _square(root * 5, t, 0.06)) * _pulse_train(t + 0.07, bpm * 2, 0.03)
    # Horns stab
    horn = _chord([root * 3, root * 4, root * 5], t, 0.09) * _pulse_train(t + 0.18, bpm / 2, 0.06)
    kick = _pulse_train(t, bpm, 0.05) * _sine(60, t, 0.48)
    snare = _noise_hit(t + (60 / bpm) * 0.5, bpm, rng, 0.022)
    ghost = _noise_hit(t + (60 / bpm) * 0.25, bpm * 2, rng, 0.010) * 0.3
    hats = _hat_pattern(t, bpm * 4, rng) * 0.32
    return bass + guitar + horn + kick + snare + ghost + hats


def _latin(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: salsa, bossa nova, cumbia, merengue, flamenco
    sub = variant % 5
    bpm = [180, 130, 110, 160, 140][sub] + rng.integers(0, 12)
    root = [146.83, 130.81, 138.59, 164.81, 123.47][sub] * (1 + rng.uniform(-0.02, 0.02))
    # Clave rhythm — 3-2 or 2-3 pattern
    beat = 60 / bpm
    clave_offsets = [0, beat * 0.5, beat * 0.75, beat * 1.0, beat * 1.5]
    clave = np.zeros_like(t)
    for off in clave_offsets:
        clave += _noise_hit(t + off, bpm * 2, rng, 0.015)
    clave *= 0.6
    # Montuno piano
    montuno = _chord([root, root * 1.25, root * 1.498], t, 0.18) * _pulse_train(t + 0.05, bpm * 2, 0.04)
    montuno2 = _chord([root * 1.498, root * 1.78, root * 2.0], t, 0.12) * _pulse_train(t + beat * 0.5, bpm * 2, 0.04)
    bass = (_sine(root / 2, t, 0.28) + _sine(root / 4, t, 0.10)) * (0.6 + 0.4 * _pulse_train(t, bpm, 0.10))
    # Congas / timbales
    conga = _noise_hit(t + beat * 0.25, bpm * 2, rng, 0.02) * 0.55
    timbale = _noise_hit(t + beat * 0.75, bpm * 2, rng, 0.018) * 0.45
    return montuno + montuno2 + bass + clave + conga + timbale


def _edm(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: bigroom, progressive, future bass, electro, hardstyle
    sub = variant % 5
    bpm = [128, 125, 150, 130, 160][sub] + rng.integers(0, 8)
    root = [130.81, 138.59, 146.83, 123.47, 116.54][sub] * (1 + rng.uniform(-0.02, 0.03))
    # Sidechain compression simulation
    sidechain = 1.0 - [0.65, 0.55, 0.45, 0.60, 0.75][sub] * _pulse_train(t, bpm, 0.09)
    # Supersaw / stacked oscillators
    detune = [0.02, 0.015, 0.025, 0.018, 0.03][sub]
    supersaw = np.zeros_like(t)
    for d in range(-2, 3):
        supersaw += _saw(root * 2 * (1 + d * detune), t, 0.12)
    supersaw *= sidechain
    # Sub bass
    sub_bass = _sine(root, t, 0.40) * sidechain
    # Kick
    kick = _pulse_train(t, bpm, 0.042) * (_sine(50 + sub * 6, t, 0.62) + _sine(75, t, 0.22))
    # Hats
    hats = _hat_pattern(t, bpm * [2, 2, 4, 2, 2][sub], rng)
    # Riser / white noise sweep
    sweep_env = np.clip(np.mod(t, 60 / bpm * 8) / (60 / bpm * 8), 0, 1)
    sweep = rng.normal(0, 0.06, t.shape) * sweep_env * 0.35
    # Drop build
    drop = _chord([root * 2, root * 3, root * 4], t, 0.10) * sidechain
    return supersaw + sub_bass + kick + hats + sweep + drop


def _punk(t: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    # Sub-styles: classic punk, hardcore, pop punk, post-punk, oi
    sub = variant % 5
    bpm = [160, 220, 170, 145, 180][sub] + rng.integers(0, 20)
    root = [73.42, 61.74, 82.41, 87.31, 69.30][sub] * (1 + rng.uniform(-0.025, 0.025))
    distort = [4.5, 7.0, 3.8, 4.0, 5.5][sub]
    # Power chords — root + fifth
    guitar = np.tanh(
        (_square(root, t, 0.44) + _square(root * 1.498, t, 0.30) + _square(root * 2.0, t, 0.14)) * distort
    )
    bass = np.tanh((_square(root / 2, t, 0.35) + _sine(root / 2, t, 0.20)) * 2.5)
    kick = _pulse_train(t, bpm, 0.042) * _sine(58 + sub * 4, t, 0.44)
    snare = _noise_hit(t + (60 / bpm) * 0.5, bpm, rng, 0.020)
    hats = _hat_pattern(t, bpm * [2, 4, 2, 2, 2][sub], rng) * 0.40
    # Occasional crash accent
    crash = _noise_hit(t, bpm / 4, rng, 0.10) * 0.15
    return guitar + bass + kick + snare + hats + crash


GENERATORS = {
    "rock": _rock,
    "classical": _classical,
    "pop": _pop,
    "hip_hop_rap": _hip_hop_rap,
    "jazz": _jazz,
    "country": _country,
    "electronic": _electronic,
    "blues": _blues,
    "reggae": _reggae,
    "metal": _metal,
    "disco": _disco,
    "folk": _folk,
    "r_and_b": _r_and_b,
    "soul": _soul,
    "funk": _funk,
    "latin": _latin,
    "edm": _edm,
    "punk": _punk,
}


def _title_for(genre: str, index: int) -> str:
    genre_token = genre.replace("_", "-")
    prefix = TITLE_PREFIXES[index % len(TITLE_PREFIXES)]
    noun = TITLE_NOUNS[(index // len(TITLE_PREFIXES)) % len(TITLE_NOUNS)]
    suffix = TITLE_SUFFIXES[(index + len(genre)) % len(TITLE_SUFFIXES)]
    return f"{genre_token}_{prefix}_{noun}_{suffix}_{index + 1:03d}.wav"


def _remove_old_generated_tracks(output_dir: Path) -> None:
    """Remove all .wav files from genre subdirs (clears old seed data on version bump)."""
    for genre_path in output_dir.iterdir():
        if genre_path.is_dir():
            for wav in genre_path.glob("*.wav"):
                wav.unlink(missing_ok=True)


def _current_version(output_dir: Path) -> str | None:
    marker = output_dir / SEED_MARKER
    if not marker.exists():
        return None
    return marker.read_text(encoding="utf-8").strip()


def ensure_seed_dataset(
    output_dir: Path = DATASET_DIR,
    tracks_per_genre: int = SEED_TRACKS_PER_GENRE,
) -> dict:
    """No-op when SEED_TRACKS_PER_GENRE is 0 (real dataset mode).

    The synthetic generator is preserved for reference but is intentionally
    disabled.  Training now runs exclusively on the real MP3s in data/genres/.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if tracks_per_genre == 0:
        # Real-dataset mode: count existing tracks and return without generating anything.
        existing = discover_tracks(output_dir)
        counts: dict[str, int] = {}
        for track in existing:
            counts[track.genre] = counts.get(track.genre, 0) + 1
        return {
            "created": 0,
            "total": sum(counts.values()),
            "counts": counts,
        }

    # ── Legacy synthetic generation (only runs if tracks_per_genre > 0) ──
    if _current_version(output_dir) != SEED_DATASET_VERSION:
        _remove_old_generated_tracks(output_dir)

    existing = discover_tracks(output_dir)
    counts = {genre: 0 for genre in GENRE_DISPLAY_NAMES}
    for track in existing:
        if track.genre in counts:
            counts[track.genre] += 1

    rng = np.random.default_rng(2026)
    t = np.linspace(0, SEED_TRACK_SECONDS, SAMPLE_RATE * SEED_TRACK_SECONDS, endpoint=False)
    created = 0

    for genre, generator in GENERATORS.items():
        genre_dir = output_dir / genre
        current_count = counts.get(genre, 0)
        index = 0
        while current_count < tracks_per_genre:
            title = _title_for(genre, index)
            target_path = genre_dir / title
            if target_path.exists():
                index += 1
                continue
            audio = generator(t, rng, index)
            _write(target_path, audio)
            created += 1
            current_count += 1
            index += 1

    final_tracks = discover_tracks(output_dir)
    final_counts = {genre: 0 for genre in GENRE_DISPLAY_NAMES}
    for track in final_tracks:
        if track.genre in final_counts:
            final_counts[track.genre] += 1

    (output_dir / SEED_MARKER).write_text(SEED_DATASET_VERSION, encoding="utf-8")

    return {
        "created": created,
        "total": sum(final_counts.values()),
        "counts": final_counts,
    }
