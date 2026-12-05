"""Fixed CQT feature extraction, persistent disk caching, anti-aliased frame stretching,
and unified precomputed 2D FFT cross-correlation index.

Fixes:
- Replaces global-max log1p(30 * C / C.max()) with percentile-anchored log compression
  so short clips and quiet verses match full-song spectrograms identically.
- Fixes stretch_frames() to low-pass / box-average BEFORE subsampling (instead of
  running backwards np.maximum(out, fftconvolve(out)) AFTER downsampling!).
- Persists CQT arrays to analysis/cache/ so 8 worker processes never recompute CQTs.
- Provides one fast SongFFTIndex reused across bed decoding, vocal decoding, and editor.
"""
from __future__ import annotations

import math
from pathlib import Path

import librosa
import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import uniform_filter1d

from .audio import SR_ANALYSIS, load_layer
from .project import Project
from .tempo import precise_bpm, tempo_ratios

SR = SR_ANALYSIS
HOP = 256
BPO = 24                                     # 2 bins per semitone
OCT = 7
FMIN = librosa.note_to_hz("C1")
NB = BPO * OCT                               # 168 frequency bins
MAX_SEMI = 6
P = MAX_SEMI * BPO // 12                     # ±12 bins = ±6 semitones
PITCH_ROWS = 2 * P + 1
FPS = SR / HOP                               # ~86.13 frames/s
CACHE_VERSION = "v2"


def row_to_semis(row: int) -> float:
    return -(row - P) * 12.0 / BPO


def semis_to_row(semis: float) -> int:
    return int(round(P - semis * BPO / 12.0))


def cqt_features(y: np.ndarray) -> np.ndarray:
    """Compute percentile-anchored log-CQT spectrogram (NB x T, float32).

    Using the 98th percentile of active frames instead of global C.max() prevents a
    single transient/scream from crushing the dynamic range of the rest of the song
    and keeps short query excerpts on the same compression curve as full songs.
    """
    C = np.abs(
        librosa.cqt(y, sr=SR, hop_length=HOP, fmin=FMIN, n_bins=NB, bins_per_octave=BPO)
    ).astype(np.float32)
    frame_e = C.mean(axis=0)
    nz = frame_e[frame_e > 1e-6]
    if nz.size:
        ref = float(np.percentile(C[:, frame_e > np.percentile(nz, 20)], 98)) + 1e-9
    else:
        ref = float(C.max()) + 1e-9
    return np.log1p(20.0 * (C / ref)).astype(np.float32)


def cached_cqt(
    project: Project,
    track: str,
    layer: str,
    *,
    include_drums: bool = False,
    prefer_stems: str = "consistent",
    mmap: bool = True,
) -> np.ndarray:
    """Load or compute+persist CQT spectrogram on disk."""
    tag = f"{CACHE_VERSION}_{layer}_{'d' if include_drums else 'nd'}_{prefer_stems}"
    cdir = project.cache_dir / f"cqt_{tag}"
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / f"{track}.npy"
    if not cpath.exists():
        y = load_layer(
            project,
            track,
            layer,
            sr=SR,
            mono=True,
            include_drums=include_drums,
            prefer_stems=prefer_stems,
        )
        feat = cqt_features(y)
        tmp = cpath.with_suffix(".tmp.npy")
        np.save(tmp, feat)
        tmp.replace(cpath)
    return np.load(cpath, mmap_mode="r" if mmap else None)


def stretch_frames(S: np.ndarray, r: float) -> np.ndarray:
    """Resample spectrogram S (F x N) along time so output frame j = source frame j*r.

    Properly anti-aliases BEFORE subsampling when r > 1.0 using fast O(F*N) 1D
    box/uniform filtering (replaces the buggy post-decimation 2D fftconvolve).
    """
    S = np.asarray(S, dtype=np.float32)
    if S.shape[1] < 2:
        return S
    if abs(r - 1.0) < 1e-4:
        return S.copy()

    src = S
    if r > 1.05:
        # Smooth BEFORE decimation with width proportional to decimation ratio
        k = max(2, int(math.ceil(r)))
        src = uniform_filter1d(S, size=k, axis=1, mode="nearest")

    n = int((src.shape[1] - 1) / r)
    if n < 1:
        return src[:, :1].copy()
    x = np.arange(n, dtype=np.float32) * np.float32(r)
    i = np.floor(x).astype(np.int32)
    f = (x - i)[None, :]
    i2 = np.minimum(i + 1, src.shape[1] - 1)
    return (src[:, i] * (1.0 - f) + src[:, i2] * f).astype(np.float32)


class SongFFTIndex:
    """Precomputed 2D FFT + integral-image index for fast 2D NCC over one song layer.

    Each query costs ONE small rfft2 + irfft2 per stretch ratio instead of re-stretching
    and re-FFTing the entire 4-minute source spectrogram every time.
    """

    def __init__(
        self,
        S: np.ndarray,
        ratios: list[float],
        max_query_frames: int = 512,
        crop0_s: float = 0.0,
    ):
        self.F = S.shape[0]
        self.H = self.F + 2 * P
        self.H_fft = next_fast_len(self.H)
        self.crop0_s = crop0_s
        self.items: list[dict] = []

        for r in ratios:
            St = stretch_frames(S, r).astype(np.float32)
            Sp = np.pad(St, ((P, P), (0, 0)))
            n = Sp.shape[1]
            nfft = next_fast_len(n + max_query_frames)
            # Keep integral images in float64 for exact variance; FFTs in float32 for 2.5x speed & 0.5x RAM
            Sp64 = Sp.astype(np.float64)
            c1 = np.cumsum(np.cumsum(np.pad(Sp64, ((1, 0), (1, 0))), axis=0), axis=1)
            c2 = np.cumsum(np.cumsum(np.pad(Sp64 * Sp64, ((1, 0), (1, 0))), axis=0), axis=1)
            self.items.append(
                {
                    "r": float(r),
                    "n": n,
                    "nfft": nfft,
                    "SF": rfft2(Sp, s=(self.H_fft, nfft)),
                    "c1": c1,
                    "c2": c2,
                }
            )

    def ncc_map(self, Q: np.ndarray, it: dict) -> np.ndarray | None:
        """Compute exact 2D normalized cross-correlation matrix (PITCH_ROWS x (n - L + 1))."""
        F, L = Q.shape
        n = it["n"]
        if n < L:
            return None
        Qc = (Q.astype(np.float32) - np.float32(Q.mean()))
        qn = float(np.linalg.norm(Qc.astype(np.float64))) + 1e-9
        nfft = it["nfft"]
        # Ensure circular convolution does not wrap if query is longer than max_query_frames
        if nfft < n + L:
            raise ValueError(f"Query length {L} exceeds index capacity ({nfft - n})")
        QF = rfft2(Qc, s=(self.H_fft, nfft))
        num = irfft2(it["SF"] * np.conj(QF), s=(self.H_fft, nfft))
        num = num[:PITCH_ROWS, : n - L + 1].astype(np.float64)

        c1, c2 = it["c1"], it["c2"]
        s1 = c1[F:, L:] - c1[:-F, L:] - c1[F:, :-L] + c1[:-F, :-L]
        s2 = c2[F:, L:] - c2[:-F, L:] - c2[F:, :-L] + c2[:-F, :-L]
        var = s2 - (s1 * s1) / (F * L)
        pos = var[var > 0]
        floor = 0.05 * float(np.median(pos)) if pos.size else 1.0
        R = num / (qn * np.sqrt(np.maximum(var, floor)))
        R[var < floor] = 0.0
        return R

    def scan_pitch_rows(self, Q: np.ndarray, integer_only: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per pitch row: (best_score, best_src_time_s, best_ratio) across all indexed ratios."""
        best_s = np.full(PITCH_ROWS, -1.0, dtype=np.float64)
        best_t = np.zeros(PITCH_ROWS, dtype=np.float64)
        best_r = np.ones(PITCH_ROWS, dtype=np.float64)
        valid_rows = np.arange(0, PITCH_ROWS, BPO // 12) if integer_only else np.arange(PITCH_ROWS)

        for it in self.items:
            R = self.ncc_map(Q, it)
            if R is None:
                continue
            sub = R[valid_rows]
            j = np.argmax(sub, axis=1)
            v = sub[np.arange(len(valid_rows)), j]
            upd = v > best_s[valid_rows]
            rows_u = valid_rows[upd]
            best_s[rows_u] = v[upd]
            best_t[rows_u] = self.crop0_s + j[upd] * it["r"] / FPS
            best_r[rows_u] = it["r"]
        return best_s, best_t, best_r

    def query(self, Q: np.ndarray, integer_only: bool = False, allowed_rows: list[int] | None = None) -> dict:
        """Best (score, ratio, semitones, src_time, row) for query Q."""
        bs, bt, br = self.scan_pitch_rows(Q, integer_only=integer_only)
        if allowed_rows is not None:
            mask = np.full(PITCH_ROWS, -1.0)
            for r in allowed_rows:
                if 0 <= r < PITCH_ROWS:
                    mask[r] = bs[r]
            row = int(np.argmax(mask))
        else:
            row = int(np.argmax(bs))
        return {
            "score": float(bs[row]),
            "ratio": float(br[row]),
            "semitones": round(float(row_to_semis(row)), 2),
            "src_time": float(bt[row]),
            "row": row,
        }


def scan_local_crop(
    Q: np.ndarray,
    S_crop: np.ndarray,
    ratios: list[float],
    crop0_s: float,
    integer_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast 2D NCC over a small source crop (e.g. ±1s around a transcript word)."""
    idx = SongFFTIndex(S_crop, ratios, max_query_frames=Q.shape[1] + 8, crop0_s=crop0_s)
    return idx.scan_pitch_rows(Q, integer_only=integer_only)


def build_song_index(
    project: Project,
    track: str,
    layer: str,
    target_bpm: float,
    *,
    fine_steps: tuple[float, ...] = (1.0,),
    include_drums: bool = False,
    prefer_stems: str = "consistent",
    max_query_frames: int = 512,
) -> SongFFTIndex:
    """Helper to build a SongFFTIndex for a track from its disk-cached CQT."""
    S = cached_cqt(project, track, layer, include_drums=include_drums, prefer_stems=prefer_stems)
    base_ratios = tempo_ratios(target_bpm, precise_bpm(project, track))
    ratios = [r * k for r in base_ratios for k in fine_steps]
    return SongFFTIndex(S, ratios, max_query_frames=max_query_frames)
