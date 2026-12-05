"""Robust BPM, beat grid, harmonic key/Camelot analysis, and mashup compatibility math.

Fixes the half/double-time bug in the old xcorr.precise_bpm() (which broke 08_you_found_me
to 82.70 BPM instead of ~76/152 BPM) by clustering IBIs into octave-equivalent beat
periods and fitting tempo via phase-coherent runs / RANSAC-like residual filtering.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import librosa
import numpy as np

from .audio import SR_ANALYSIS, load_audio
from .project import Project

NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
NOTE_TO_PC = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

# Temperley (2007) pop/rock key profiles (stronger on modern pop than Krumhansl alone)
MAJ_PROF = np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0], dtype=np.float64)
MIN_PROF = np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0], dtype=np.float64)
KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)

# Camelot number for major keys indexed by tonic pitch class
CAM_MAJ = {0: 8, 7: 9, 2: 10, 9: 11, 4: 12, 11: 1, 6: 2, 1: 3, 8: 4, 3: 5, 10: 6, 5: 7}


def camelot_code(tonic: int, mode: str) -> str:
    if mode == "major":
        return f"{CAM_MAJ[tonic % 12]}B"
    return f"{CAM_MAJ[(tonic + 3) % 12]}A"


def parse_key(key_str: str) -> tuple[int, str]:
    parts = key_str.strip().split()
    tonic = NOTE_TO_PC[parts[0]]
    mode = "minor" if len(parts) > 1 and parts[1].lower().startswith("min") else "major"
    return tonic, mode


def relative_major_tonic(tonic: int, mode: str) -> int:
    """Map a key to its diatonic major-scale root (e.g. A minor -> C major = 0).
    Songs sharing the same diatonic major root share the exact same 7-note scale!
    """
    return tonic % 12 if mode == "major" else (tonic + 3) % 12


def best_semitone_shift(src_tonic: int, src_mode: str, target_tonic: int, target_mode: str) -> int:
    """Minimal semitone shift in [-6, +6] to align src key's scale with target key's scale."""
    src_maj = relative_major_tonic(src_tonic, src_mode)
    tgt_maj = relative_major_tonic(target_tonic, target_mode)
    d = (tgt_maj - src_maj) % 12
    return d - 12 if d > 6 else d


def best_tempo_ratio(src_bpm: float, target_bpm: float, lo: float = 0.6, hi: float = 1.8) -> float:
    """Closest octave-equivalent stretch ratio (target_bpm / src_bpm * 2^k) to 1.0."""
    cands = tempo_ratios(target_bpm, src_bpm, lo=lo, hi=hi)
    if not cands:
        return target_bpm / max(1e-6, src_bpm)
    return min(cands, key=lambda r: abs(math.log2(r)))


def tempo_ratios(bpm_target: float, bpm_src: float, lo: float = 0.55, hi: float = 1.9) -> list[float]:
    """Candidate stretch ratios: tempo ratio and its half/double, within [lo, hi]."""
    base = bpm_target / max(1e-6, bpm_src)
    return [base * k for k in (0.5, 1.0, 2.0) if lo <= base * k <= hi]


def precise_bpm_from_beats(beats: np.ndarray) -> float:
    """Robustly estimate constant DAW tempo from Beat This! beat timestamps.

    Handles half-time / double-time tracking flips (e.g. 08_you_found_me, 09_use_somebody)
    by normalizing every valid IBI to a common octave band around the dominant IBI mode,
    then fitting a line ONLY over coherent beat segments (never accumulating broken
    round(0.5) == 0 beat indices!).
    """
    b = np.asarray(beats, dtype=np.float64)
    if len(b) < 4:
        return 120.0
    ibi = np.diff(b)
    valid = ibi[(ibi > 0.2) & (ibi < 2.0)]
    if len(valid) < 3:
        return 120.0

    # 1. Find dominant IBI period via histogram on fine grid (1 ms resolution)
    med = float(np.median(valid))

    # Fold octave-related IBIs (near 0.5*med or 2*med) to check coherent period
    def fold_to(x: np.ndarray, ref: float) -> np.ndarray:
        y = x.copy()
        while np.any(y < 0.707 * ref):
            y = np.where(y < 0.707 * ref, y * 2.0, y)
        while np.any(y > 1.414 * ref):
            y = np.where(y > 1.414 * ref, y * 0.5, y)
        return y

    folded = fold_to(valid, med)
    period_est = float(np.median(folded))
    # Refine around the tight inlier cluster (±4% of folded median)
    inliers = folded[np.abs(folded - period_est) < 0.04 * period_est]
    if len(inliers) >= 5:
        period_est = float(np.median(inliers))

    # 2. Extract contiguous runs where every step is a clean multiple (0.5x, 1x, or 2x)
    #    of period_est, using exact fractional beat steps (0.5, 1.0, 2.0) so half-beats
    #    advance idx by +0.5 instead of +0!
    ratios = ibi / period_est
    allowed = np.array([0.5, 1.0, 2.0])
    nearest_idx = np.argmin(np.abs(ratios[:, None] - allowed[None, :]), axis=1)
    step = allowed[nearest_idx]
    step_ok = np.abs(ratios - step) < 0.08 * step

    # Build contiguous phase-coherent runs and fit weighted linear slope across runs
    # (Each run has its own intercept so phase slips at glitches don't bias the slope!)
    runs: list[tuple[np.ndarray, np.ndarray]] = []
    cur_x = [0.0]
    cur_y = [float(b[0])]
    for k in range(len(ibi)):
        if step_ok[k]:
            cur_x.append(cur_x[-1] + float(step[k]))
            cur_y.append(float(b[k + 1]))
        else:
            if len(cur_x) >= 8:
                runs.append((np.array(cur_x), np.array(cur_y)))
            cur_x = [0.0]
            cur_y = [float(b[k + 1])]
    if len(cur_x) >= 8:
        runs.append((np.array(cur_x), np.array(cur_y)))

    if not runs:
        return 60.0 / period_est

    # Pooled within-run least-squares slope: sum((x - x_mean)*(y - y_mean)) / sum((x - x_mean)^2)
    # Using only runs whose individual slope agrees within 3% of period_est
    num, den = 0.0, 0.0
    for rx, ry in runs:
        dx = rx - rx.mean()
        dy = ry - ry.mean()
        d2 = float(np.dot(dx, dx))
        if d2 < 1e-6:
            continue
        s = float(np.dot(dx, dy)) / d2
        if abs(s - period_est) < 0.03 * period_est:
            num += float(np.dot(dx, dy))
            den += d2

    slope = (num / den) if den > 1.0 else period_est
    return float(60.0 / slope)


def load_beats(project: Project, track: str) -> dict:
    p = project.beats_dir / f"{track}.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def precise_bpm(project: Project, track: str) -> float:
    return precise_bpm_from_beats(np.asarray(load_beats(project, track)["beats"], dtype=np.float64))


def detect_key(y: np.ndarray, sr: int = SR_ANALYSIS) -> tuple[float, int, str]:
    """Detect musical key using combined Temperley + Krumhansl-Schmuckler chroma correlation."""
    # Use middle 80% if track is long (avoids silent intros/outros/applause)
    n = len(y)
    if n > sr * 30:
        y = y[int(0.08 * n) : int(0.92 * n)]
    h = librosa.effects.harmonic(y)
    chroma = librosa.feature.chroma_cqt(y=h, sr=sr, bins_per_octave=36)
    # Energy-weighted mean chroma (loud chorus/hook frames weigh more than quiet intros)
    weights = np.sum(chroma * chroma, axis=0) + 1e-9
    mean_c = np.average(chroma, axis=1, weights=weights)

    best = (-2.0, 0, "major")
    for t in range(12):
        for mode, p1, p2 in (("major", MAJ_PROF, KS_MAJ), ("minor", MIN_PROF, KS_MIN)):
            r1 = float(np.corrcoef(mean_c, np.roll(p1, t))[0, 1])
            r2 = float(np.corrcoef(mean_c, np.roll(p2, t))[0, 1])
            r = 0.5 * (r1 + r2)
            if r > best[0]:
                best = (r, t, mode)
    return best


def analyze_track_features(project: Project, track: str) -> dict:
    """Compute BPM, key, Camelot, duration, and energy profile for a track."""
    # Prefer full audio; fall back to instrumental stems
    wav = project.mashup_wav() if track.startswith("00_") else (project.sources_dir / f"{track}.wav")
    if wav and wav.exists():
        y, sr = load_audio(wav, sr=SR_ANALYSIS, mono=True)
    else:
        y = load_audio(project.vocal_stem_path(track, prefer="best"), sr=SR_ANALYSIS, mono=True)[0]
        sr = SR_ANALYSIS

    bpm = precise_bpm(project, track) if (project.beats_dir / f"{track}.json").exists() else float(
        np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0]
    )
    conf, tonic, mode = detect_key(y, sr=sr)
    return {
        "track": track,
        "duration": round(len(y) / sr, 2),
        "bpm": round(bpm, 3),
        "key": f"{NOTES[tonic]} {mode}",
        "tonic": tonic,
        "mode": mode,
        "camelot": camelot_code(tonic, mode),
        "key_conf": round(conf, 3),
    }
