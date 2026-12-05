"""Unified, fast, accurate mashup decoder & audio-driven stitcher.

Replaces the 6 fragmented legacy scripts (align.py, decode.py, test30.py, vocal_hybrid.py,
word_decode.py, stitch.py) with one clean, indexed pipeline:

1. Pre-warms disk-cached CQTs once for mashup + all sources.
2. Bed decoder: 2-bar sliding windows on Beat This! downbeats against precomputed
   SongFFTIndex instances (1 worker per source song), NaN-masked diagonal lag smoothing
   (no -0.5 padding corruption!), integer-semitone pitch constraint, bar-level Viterbi.
3. Vocal decoder: Inverted song-parallel SongFFTIndex search!
   - Never randomly drops word occurrences (uses full-song FFT when occurrences > 12).
   - Never rebuilds full-song FFTs per blind query (builds 1 index per song, serves ALL
     blind + frequent-word queries in milliseconds!).
   - Estimates per-song integer semitone shift from high-margin anchors.
   - Calibrated Viterbi with adaptive noise-floor 'unknown' state.
   - Passage re-matching + parallel context-padded formant Rubber Band rendering +
     frame-accurate STFT Viterbi stitching with proper center-aligned crossfades.
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import maximum_filter1d

from .audio import (
    SR_RENDER,
    audio_duration,
    load_layer,
    mix_and_master,
    render_clip,
    render_clips_parallel,
    spectral_fit,
    stft_mag,
)
from .cqt import (
    BPO,
    FPS,
    PITCH_ROWS,
    P,
    SongFFTIndex,
    build_song_index,
    cached_cqt,
    row_to_semis,
    scan_local_crop,
    semis_to_row,
)
from .lyrics import LyricIndex, load_scribe_words
from .project import Project
from .tempo import load_beats, precise_bpm, tempo_ratios

# ===================================================================== workers
_W_CTX: dict = {}


def _bed_worker_init(project_name: str, bpm_m: float, prefer_stems: str, q_list: list, m_frames: np.ndarray):
    _W_CTX.clear()
    _W_CTX.update(
        project=Project.load(project_name),
        bpm_m=bpm_m,
        prefer_stems=prefer_stems,
        Qs=q_list,
        m_frames=m_frames,
    )


def _bed_worker(track: str) -> tuple[str, dict]:
    proj: Project = _W_CTX["project"]
    Qs: list[np.ndarray] = _W_CTX["Qs"]
    m_frames: np.ndarray = _W_CTX["m_frames"]
    nwin = len(Qs)
    max_L = max(q.shape[1] for q in Qs) + 8
    idx = build_song_index(
        proj,
        track,
        "inst",
        _W_CTX["bpm_m"],
        include_drums=False,
        prefer_stems=_W_CTX["prefer_stems"],
        max_query_frames=max_L,
    )
    valid_rows = np.arange(0, PITCH_ROWS, BPO // 12)  # integer semitones
    M0 = int(m_frames.max()) + 1
    best = {
        "score": np.full(nwin, -1.0, dtype=np.float32),
        "raw": np.zeros(nwin, dtype=np.float32),
        "semis": np.zeros(nwin, dtype=np.float32),
        "src0": np.zeros(nwin, dtype=np.float32),
        "ratio": np.ones(nwin, dtype=np.float32),
    }

    for it in idx.items:
        n = it["n"]
        min_L = min(q.shape[1] for q in Qs)
        if n < min_L + 2:
            continue
        ns_max = n - min_L + 1
        # Use NaN (not -0.5!) outside valid source bounds so diagonal averaging never dilutes edges
        Lg = np.full((nwin, len(valid_rows), ns_max + M0), np.nan, dtype=np.float32)
        for i, Q in enumerate(Qs):
            R = idx.ncc_map(Q, it)
            if R is None:
                continue
            sub = R[valid_rows]
            ns = sub.shape[1]
            off = M0 - int(m_frames[i])
            Lg[i, :, off : off + ns] = sub

        # Tolerate ±1 frame beat-grid rounding along lag axis (ignoring NaNs)
        Lg_f = np.where(np.isnan(Lg), -1e9, Lg)
        Lg_f = maximum_filter1d(Lg_f, size=3, axis=2)
        Lg = np.where(Lg_f < -1e8, np.nan, Lg_f)

        # NaN-safe 3-window diagonal average (neighboring bars at identical lag)
        D = np.empty_like(Lg)
        for i in range(nwin):
            lo, hi = max(0, i - 1), min(nwin, i + 2)
            sl = Lg[lo:hi]
            cnt = np.sum(~np.isnan(sl), axis=0)
            s = np.nansum(sl, axis=0)
            # Only trust lag where current window itself is valid
            valid_cur = ~np.isnan(Lg[i])
            D[i] = np.where(valid_cur & (cnt > 0), s / np.maximum(cnt, 1), -1.0)

        for i in range(nwin):
            ri, li = np.unravel_index(int(np.argmax(D[i])), D[i].shape)
            sc = float(D[i, ri, li])
            if sc > best["score"][i]:
                s_frame = li - M0 + int(m_frames[i])
                row = int(valid_rows[ri])
                best["score"][i] = sc
                best["raw"][i] = float(Lg[i, ri, li]) if not np.isnan(Lg[i, ri, li]) else sc
                best["semis"][i] = float(row_to_semis(row))
                best["src0"][i] = float(s_frame * it["r"] / FPS)
                best["ratio"][i] = float(it["r"])
    return track, best


def _vocal_song_worker_init(
    project_name: str,
    bpm_m: float,
    prefer_stems: str,
    m_cqt_path: str,
    word_jobs: list[tuple[int, str, float, float]],
    occ_by_track: dict[str, dict[str, list[tuple[float, float]]]],
):
    _W_CTX.clear()
    _W_CTX.update(
        project=Project.load(project_name),
        bpm_m=bpm_m,
        prefer_stems=prefer_stems,
        M=np.load(m_cqt_path, mmap_mode="r"),
        word_jobs=word_jobs,
        occ_by_track=occ_by_track,
    )


def _vocal_song_worker(track: str) -> tuple[str, dict[int, list[dict]]]:
    """Song-parallel vocal matching: builds SongFFTIndex ONCE for this track, then scores
    EVERY word query that either has occurrences in this track OR needs a blind search.
    Eliminates 100% of repeated full-song FFTs and never drops common-word occurrences!
    """
    proj: Project = _W_CTX["project"]
    M: np.ndarray = _W_CTX["M"]
    word_jobs: list[tuple[int, str, float, float]] = _W_CTX["word_jobs"]
    track_occ: dict[str, list[tuple[float, float]]] = _W_CTX["occ_by_track"].get(track, {})

    S = cached_cqt(proj, track, "vocals", prefer_stems=_W_CTX["prefer_stems"], mmap=True)
    base_ratios = tempo_ratios(_W_CTX["bpm_m"], precise_bpm(proj, track))
    fine_ratios = [r * k for r in base_ratios for k in (0.985, 1.0, 1.015)]

    max_q = max((max(16, int((b - a) * FPS) + 4) for _, _, a, b in word_jobs), default=128)
    full_idx = SongFFTIndex(S, base_ratios, max_query_frames=max_q)
    valid_rows = np.arange(0, PITCH_ROWS, BPO // 12)  # integer semitones

    # Per word index -> list of candidate dicts from this track
    per_word: dict[int, list[dict]] = {}

    for wi, tok, a, b in word_jobs:
        f0 = max(0, int(round(a * FPS)))
        f1 = min(M.shape[1], int(round(b * FPS)))
        if f1 - f0 < 10:
            continue
        Q = M[:, f0:f1]
        occs = track_occ.get(tok, [])
        cands: list[dict] = []

        if 0 < len(occs) <= 12:
            # Few occurrences -> ultra-fast local crop with ±1.5% fine tempo steps
            for cs, ce in occs:
                lo = max(0, int((cs - 0.55) * FPS))
                hi = min(S.shape[1], int((ce + 0.85) * FPS))
                if hi - lo < Q.shape[1] + 4:
                    continue
                bs, bt, br = scan_local_crop(Q, S[:, lo:hi], fine_ratios, lo / FPS, integer_only=True)
                cands.append({"track": track, "rows": bs, "src": bt, "ratio": br, "how": "text"})
        else:
            # Either >12 occurrences (common word -> score ALL occurrences from 1 FFT!)
            # OR 0 occurrences (blind search candidate in the same single FFT pass!)
            best_s_blind = np.full(PITCH_ROWS, -1.0)
            best_t_blind = np.zeros(PITCH_ROWS)
            best_r_blind = np.ones(PITCH_ROWS)
            # For frequent text words, track best score inside the union of all occurrence windows
            best_s_occ = np.full(PITCH_ROWS, -1.0) if occs else None
            best_t_occ = np.zeros(PITCH_ROWS) if occs else None
            best_r_occ = np.ones(PITCH_ROWS) if occs else None

            for it in full_idx.items:
                R = full_idx.ncc_map(Q, it)
                if R is None:
                    continue
                r_val = it["r"]
                sub = R[valid_rows]
                # Global blind peak
                j = np.argmax(sub, axis=1)
                v = sub[np.arange(len(valid_rows)), j]
                upd = v > best_s_blind[valid_rows]
                ru = valid_rows[upd]
                best_s_blind[ru] = v[upd]
                best_t_blind[ru] = j[upd] * r_val / FPS
                best_r_blind[ru] = r_val

                # If this word occurs in the track (>12 times), check EVERY occurrence mask
                if occs and best_s_occ is not None:
                    n_cols = sub.shape[1]
                    mask = np.zeros(n_cols, dtype=bool)
                    for cs, ce in occs:
                        c0 = max(0, int(((cs - 0.55) * FPS) / r_val))
                        c1 = min(n_cols, int(((ce + 0.55) * FPS) / r_val) + 1)
                        if c1 > c0:
                            mask[c0:c1] = True
                    if mask.any():
                        masked = np.where(mask[None, :], sub, -2.0)
                        jo = np.argmax(masked, axis=1)
                        vo = masked[np.arange(len(valid_rows)), jo]
                        updo = vo > best_s_occ[valid_rows]
                        ruo = valid_rows[updo]
                        best_s_occ[ruo] = vo[updo]
                        best_t_occ[ruo] = jo[updo] * r_val / FPS
                        best_r_occ[ruo] = r_val

            if occs and best_s_occ is not None and best_s_occ.max() > -0.5:
                cands.append({"track": track, "rows": best_s_occ, "src": best_t_occ, "ratio": best_r_occ, "how": "text"})
            cands.append({"track": track, "rows": best_s_blind, "src": best_t_blind, "ratio": best_r_blind, "how": "blind"})

        # Keep top 2 distinct candidates per track per word to keep IPC small
        cands.sort(key=lambda c: -float(c["rows"].max()))
        keep, seen = [], set()
        for c in cands:
            r_top = int(np.argmax(c["rows"]))
            key = round(float(c["src"][r_top]), 1)
            if key not in seen:
                seen.add(key)
                keep.append(c)
            if len(keep) >= 2:
                break
        if keep:
            per_word[wi] = keep

    return track, per_word


# ===================================================================== bed decoding
def decode_beds(
    project: Project,
    *,
    prefer_stems: str = "htdemucs",
    max_time: float | None = None,
    max_layers: int = 2,
    z_min: float = 2.0,
    s_min: float = 0.45,
    switch_cost: float = 0.25,
) -> list[dict]:
    """Decode instrumental beds on the Beat This! downbeat bar grid."""
    mash = project.mashup_track()
    if not mash:
        raise RuntimeError("No mashup track found in project")
    tracks = project.source_tracks()
    bpm_m = precise_bpm(project, mash)
    binfo = load_beats(project, mash)
    downs = np.asarray(binfo["downbeats"], dtype=np.float64)
    if max_time is not None:
        downs = downs[downs <= max_time + 4.0]

    Mi = cached_cqt(project, mash, "inst", include_drums=False, prefer_stems=prefer_stems, mmap=False)
    # Pre-warm all source instrumental CQTs in parallel once
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        list(ex.map(lambda t: cached_cqt(project, t, "inst", include_drums=False, prefer_stems=prefer_stems), tracks))

    Qs, m_frames, bar_starts, bar_ends = [], [], [], []
    for j in range(len(downs) - 2):
        s0, s1 = float(downs[j]), float(downs[j + 2])
        if max_time is not None and s0 >= max_time:
            break
        f0, f1 = int(round(s0 * FPS)), int(round(s1 * FPS))
        if f1 <= Mi.shape[1] and f1 - f0 >= 16:
            Qs.append(Mi[:, f0:f1])
            m_frames.append(f0)
            bar_starts.append(float(downs[j]))
            bar_ends.append(float(downs[j + 1]))

    if not Qs:
        return []
    m_frames_arr = np.asarray(m_frames, dtype=np.int32)

    workers = min(8, os.cpu_count() or 4, len(tracks))
    res: dict[str, dict] = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_bed_worker_init,
        initargs=(project.name, bpm_m, prefer_stems, Qs, m_frames_arr),
    ) as ex:
        for t, o in ex.map(_bed_worker, tracks):
            res[t] = o

    # Robust z-score across songs per bar window
    nwin = len(Qs)
    S_mat = np.stack([res[t]["score"] for t in tracks], axis=0)  # (T, nwin)
    med = np.median(S_mat, axis=0)
    mad = np.median(np.abs(S_mat - med), axis=0) * 1.4826 + 0.02
    Z_mat = (S_mat - med) / mad

    # Viterbi for primary bed track (plus silent/none state) to eliminate single-bar flicker
    K = len(tracks)
    emit = np.zeros((K + 1, nwin), dtype=np.float64)
    for j in range(K):
        ok = (S_mat[j] >= s_min) & (Z_mat[j] >= z_min)
        emit[j] = np.where(ok, S_mat[j], -0.5)
    emit[K] = s_min * 0.9  # none state

    V = emit[:, 0].copy()
    back = np.zeros((K + 1, nwin), dtype=np.int32)
    for i in range(1, nwin):
        best_prev = int(np.argmax(V))
        stay = V
        sw = V[best_prev] - switch_cost
        choose = stay >= sw
        back[:, i] = np.where(choose, np.arange(K + 1), best_prev)
        V = np.where(choose, stay, sw) + emit[:, i]
    primary = np.zeros(nwin, dtype=np.int32)
    primary[-1] = int(np.argmax(V))
    for i in range(nwin - 1, 0, -1):
        primary[i - 1] = back[primary[i], i]

    # Collect per-bar assignments (primary + optional strong secondary layer)
    bar_cands: list[list[dict]] = []
    for i in range(nwin):
        picks: list[dict] = []
        p_idx = int(primary[i])
        if p_idx < K and S_mat[p_idx, i] >= s_min and Z_mat[p_idx, i] >= z_min:
            t = tracks[p_idx]
            o = res[t]
            picks.append(
                {
                    "track": t,
                    "score": float(o["score"][i]),
                    "z": float(Z_mat[p_idx, i]),
                    "src": float(max(0.0, o["src0"][i])),
                    "semis": float(o["semis"][i]),
                    "ratio": float(o["ratio"][i]),
                }
            )
        if max_layers >= 2:
            # Optional secondary bed if it strongly stands out independently
            order = np.argsort(-S_mat[:, i])
            for idx_s in order:
                idx_s = int(idx_s)
                if idx_s == p_idx:
                    continue
                if S_mat[idx_s, i] >= max(s_min + 0.12, 0.58) and Z_mat[idx_s, i] >= max(z_min + 1.0, 3.0):
                    t = tracks[idx_s]
                    o = res[t]
                    picks.append(
                        {
                            "track": t,
                            "score": float(o["score"][i]),
                            "z": float(Z_mat[idx_s, i]),
                            "src": float(max(0.0, o["src0"][i])),
                            "semis": float(o["semis"][i]),
                            "ratio": float(o["ratio"][i]),
                        }
                    )
                    break
        bar_cands.append(picks)

    # Merge contiguous bars with the same track, semitones, and continuous source position
    segs, active = [], {}
    for i, picks in enumerate(bar_cands):
        seen = set()
        for c in picks:
            t = c["track"]
            prev = active.get(t)
            if (
                prev
                and prev["b1"] == i - 1
                and abs(prev["semis"] - c["semis"]) < 0.6
                and abs(prev["src"] + (bar_starts[i] - prev["start"]) * prev["ratio"] - c["src"]) < 0.25
            ):
                prev["b1"] = i
                prev["end"] = bar_ends[i]
                prev["scores"].append(c["score"])
            else:
                if prev:
                    segs.append(prev)
                active[t] = {
                    "layer": "inst",
                    "track": t,
                    "b0": i,
                    "b1": i,
                    "start": bar_starts[i],
                    "end": bar_ends[i],
                    "src": c["src"],
                    "semis": c["semis"],
                    "ratio": c["ratio"],
                    "scores": [c["score"]],
                    "origin": "decoder",
                }
            seen.add(t)
        for t in list(active):
            if t not in seen:
                segs.append(active.pop(t))
    segs.extend(active.values())

    out = []
    for s in sorted(segs, key=lambda x: x["start"]):
        if max_time is not None and s["start"] >= max_time:
            continue
        end = min(s["end"], max_time) if max_time is not None else s["end"]
        out.append(
            {
                "layer": "inst",
                "track": s["track"],
                "start": round(s["start"], 3),
                "end": round(end, 3),
                "src": round(max(0.0, s["src"]), 3),
                "semis": round(s["semis"], 1),
                "ratio": round(s["ratio"], 4),
                "score": round(float(np.mean(s["scores"])), 3),
                "origin": "decoder",
            }
        )
    return out


# ===================================================================== vocal decoding & stitching
def decode_vocals(
    project: Project,
    *,
    prefer_stems: str = "consistent",
    render_stems: str = "best",
    max_time: float | None = None,
    pad_s: float = 0.4,
    switch_cost: float = 2.0,
    core_bonus: float = 0.08,
    formant: bool = True,
) -> tuple[pd.DataFrame, list[dict], np.ndarray]:
    """Decode & audio-stitch vocal passages using inverted song-parallel SongFFTIndex."""
    mash = project.mashup_track()
    if not mash:
        raise RuntimeError("No mashup track found")
    tracks = project.source_tracks()
    bpm_m = precise_bpm(project, mash)

    # Load mashup words (from Scribe)
    mwords = load_scribe_words(project.lyrics_dir / f"{mash}.json")
    if max_time is not None:
        mwords = [w for w in mwords if w["s"] < max_time]
    if not mwords:
        raise RuntimeError(f"No Scribe words found for {mash}")

    # Pre-warm disk-cached CQTs for mashup + all sources
    cached_cqt(project, mash, "vocals", prefer_stems=prefer_stems, mmap=True)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        list(ex.map(lambda t: cached_cqt(project, t, "vocals", prefer_stems=prefer_stems), tracks))

    tag = f"v2_vocals_nd_{prefer_stems}"
    m_cqt_path = project.cache_dir / f"cqt_{tag}" / f"{mash}.npy"

    # Build word query spans (clamped >= 0!)
    word_jobs: list[tuple[int, str, float, float]] = []
    for i, w in enumerate(mwords):
        a, b = max(0.0, w["s"] - 0.03), w["e"] + 0.03
        if b - a < 0.22:
            c = 0.5 * (a + b)
            a, b = max(0.0, c - 0.11), c + 0.11
        word_jobs.append((i, w["tok"], a, b))

    # Build full lyric occurrence map per track (ZERO random truncation!)
    lidx = LyricIndex(project, tracks)
    occ_by_track: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(dict)
    for t in tracks:
        ws = lidx.words_by_track.get(t, [])
        tok_map: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for w in ws:
            tok_map[w["tok"]].append((w["s"], w["e"]))
        occ_by_track[t] = dict(tok_map)

    # Run song-parallel indexed search
    workers = min(8, os.cpu_count() or 4, len(tracks))
    all_cands: list[list[dict]] = [[] for _ in range(len(mwords))]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_vocal_song_worker_init,
        initargs=(project.name, bpm_m, prefer_stems, str(m_cqt_path), word_jobs, dict(occ_by_track)),
    ) as ex:
        for _, per_word in ex.map(_vocal_song_worker, tracks):
            for wi, clist in per_word.items():
                all_cands[wi].extend(clist)

    # Keep top 8 candidates per word AND compute adaptive empirical noise floor per word
    top_cands: list[list[dict]] = []
    noise_floors: list[float] = []
    for clist in all_cands:
        clist.sort(key=lambda c: -float(c["rows"].max()))
        # Estimate noise floor from 85th percentile of candidate peaks (non-matching songs)
        peaks = [float(c["rows"].max()) for c in clist]
        nf = float(np.percentile(peaks[2:], 85)) if len(peaks) > 5 else 0.42
        noise_floors.append(max(0.38, min(0.62, nf + 0.04)))
        keep, seen = [], set()
        for c in clist:
            r_top = int(np.argmax(c["rows"]))
            key = (c["track"], round(float(c["src"][r_top]), 1))
            if key not in seen:
                seen.add(key)
                keep.append(c)
            if len(keep) >= 8:
                break
        top_cands.append(keep)

    # Estimate canonical integer-semitone transposition per song from high-margin anchors
    votes: dict[str, Counter] = defaultdict(Counter)
    for keep in top_cands:
        if len(keep) >= 2:
            s0 = float(keep[0]["rows"].max())
            s1 = float(keep[1]["rows"].max())
            if s0 > 0.65 and (s0 - s1 >= 0.06 or keep[0]["how"] == "text"):
                votes[keep[0]["track"]][int(np.argmax(keep[0]["rows"]))] += 1
        elif keep and float(keep[0]["rows"].max()) > 0.72:
            votes[keep[0]["track"]][int(np.argmax(keep[0]["rows"]))] += 1
    mode_row = {t: v.most_common(1)[0][0] for t, v in votes.items()}

    # Build calibrated Viterbi states
    states: list[list[dict]] = []
    for keep, nf, w in zip(top_cands, noise_floors, mwords):
        st: list[dict] = []
        for c in keep:
            r_best = int(np.argmax(c["rows"]))
            r = mode_row.get(c["track"], r_best)
            sc = float(c["rows"][r])
            if float(c["rows"][r_best]) - sc > 0.14:
                r = r_best
                sc = float(c["rows"][r_best]) - 0.08
            # Mild prior bonus for exact lyric match over blind noise
            bonus = 0.04 if c["how"] == "text" else 0.0
            st.append(
                {
                    "track": c["track"],
                    "row": r,
                    "score": sc + bonus,
                    "raw_score": sc,
                    "src": float(c["src"][r]),
                    "ratio": float(c["ratio"][r]),
                    "how": c["how"],
                    "t": w["s"],
                }
            )
        # Adaptive unknown/none state calibrated to the word's non-match noise floor
        st.append({"track": None, "row": P, "score": nf, "raw_score": 0.0, "src": 0.0, "ratio": 1.0, "how": "none", "t": w["s"]})
        states.append(st)

    # Viterbi over word sequence
    V = [[s["score"] for s in states[0]]]
    B = [[0] * len(states[0])]
    for i in range(1, len(states)):
        v_row, b_row = [], []
        for s in states[i]:
            best_val, best_j = -1e9, 0
            for j, p in enumerate(states[i - 1]):
                tr = 0.0
                if s["track"] and p["track"] == s["track"]:
                    cont = abs(p["src"] + (s["t"] - p["t"]) * p["ratio"] - s["src"]) < 0.30
                    tr = 0.32 if cont else 0.0
                elif s["track"] != p["track"]:
                    tr = -0.08
                val = V[-1][j] + tr
                if val > best_val:
                    best_val, best_j = val, j
            v_row.append(best_val + s["score"])
            b_row.append(best_j)
        V.append(v_row)
        B.append(b_row)

    path = [int(np.argmax(V[-1]))]
    for i in range(len(states) - 1, 0, -1):
        path.append(B[i][path[-1]])
    path.reverse()

    word_rows = []
    for i, (k, w) in enumerate(zip(path, mwords)):
        s = states[i][k]
        word_rows.append(
            {
                "i": i,
                "word": w["tok"],
                "start": round(w["s"], 3),
                "end": round(w["e"], 3),
                "track": s["track"] or "",
                "semis": round(row_to_semis(s["row"]), 1),
                "src": round(max(0.0, s["src"]), 3),
                "ratio": round(s["ratio"], 4),
                "score": round(s["raw_score"], 3),
                "how": s["how"],
            }
        )
    word_df = pd.DataFrame(word_rows)

    # Merge contiguous words into passages and re-match each passage as a whole
    passages = _merge_passages(word_df)
    passages = _rematch_passages(project, mash, passages, prefer_stems=prefer_stems)

    # Audio-driven frame Viterbi stitching
    full_dur = audio_duration(project.vocal_stem_path(mash, prefer=render_stems))
    span_end = min(full_dur, (max_time + 1.0) if max_time is not None else full_dur)
    n_samples = int(round(span_end * SR_RENDER))
    target = load_layer(project, mash, "vocals", sr=SR_RENDER, mono=True, prefer_stems=render_stems)[:n_samples]

    mix, segs = _stitch_passages(
        project,
        passages,
        target,
        n_samples,
        render_stems=render_stems,
        pad_s=pad_s,
        switch_cost=switch_cost,
        core_bonus=core_bonus,
        formant=formant,
    )
    return word_df, segs, mix


def _merge_passages(df: pd.DataFrame) -> list[dict]:
    sub = df[df["track"] != ""].reset_index(drop=True)
    out: list[dict] = []
    for r in sub.itertuples():
        p = out[-1] if out else None
        if (
            p
            and p["track"] == r.track
            and abs(p["semis"] - r.semis) < 0.6
            and r.start - p["end"] < 1.2
            and abs(p["src"] + (r.start - p["start"]) * p["ratio"] - r.src) < 0.5
        ):
            p["end"] = r.end
            p["words"] += " " + r.word
            p["n"] += 1
        else:
            out.append(
                {
                    "track": r.track,
                    "start": float(r.start),
                    "end": float(r.end),
                    "src": float(r.src),
                    "semis": float(r.semis),
                    "ratio": float(r.ratio),
                    "words": str(r.word),
                    "n": 1,
                }
            )
    return out


def _rematch_passages(project: Project, mash: str, passages: list[dict], prefer_stems: str) -> list[dict]:
    M = cached_cqt(project, mash, "vocals", prefer_stems=prefer_stems, mmap=True)
    scqt_cache: dict[str, np.ndarray] = {}

    def one(p: dict) -> dict:
        t = p["track"]
        if t not in scqt_cache:
            scqt_cache[t] = cached_cqt(project, t, "vocals", prefer_stems=prefer_stems, mmap=True)
        S = scqt_cache[t]
        a = max(0.0, p["start"] - 0.03)
        b = p["end"] + 0.03
        if b - a < 0.35:
            c = 0.5 * (a + b)
            a, b = max(0.0, c - 0.175), c + 0.175
        f0, f1 = int(round(a * FPS)), min(M.shape[1], int(round(b * FPS)))
        if f1 - f0 < 8:
            return dict(p, score=0.0)
        Q = M[:, f0:f1]
        s0 = p["src"] - (p["start"] - a) * p["ratio"]
        lo = max(0, int((s0 - 4.0) * FPS))
        hi = min(S.shape[1], int((s0 + 4.0 + (b - a) * p["ratio"] * 1.1) * FPS))
        if hi - lo < Q.shape[1] + 4:
            return dict(p, score=0.0)
        rs = [p["ratio"] * k for k in (0.985, 0.992, 1.0, 1.008, 1.015)]
        bs, bt, br = scan_local_crop(Q, S[:, lo:hi], rs, lo / FPS, integer_only=True)
        row0 = semis_to_row(round(p["semis"]))
        # Restrict to integer semitone row0 (already aligned)
        cand_rows = [r for r in (row0 - 2, row0, row0 + 2) if 0 <= r < len(bs)]
        r = max(cand_rows, key=lambda k: bs[k])
        q = dict(p)
        q.update(
            score=float(bs[r]),
            semis=round(float(row_to_semis(r)), 1),
            ratio=float(br[r]),
            src=max(0.0, float(bt[r] + (p["start"] - a) * br[r])),
        )
        return q

    return [one(p) for p in passages]


def _stitch_passages(
    project: Project,
    passages: list[dict],
    target: np.ndarray,
    n_samples: int,
    *,
    render_stems: str = "best",
    pad_s: float = 0.4,
    switch_cost: float = 2.0,
    core_bonus: float = 0.08,
    formant: bool = True,
) -> tuple[np.ndarray, list[dict]]:
    if not passages:
        return np.zeros(n_samples, dtype=np.float32), []

    # Load each needed source vocal stem ONCE into memory
    src_audio: dict[str, np.ndarray] = {}
    for p in passages:
        t = p["track"]
        if t not in src_audio:
            src_audio[t] = load_layer(project, t, "vocals", sr=SR_RENDER, mono=True, prefer_stems=render_stems)

    # Prepare parallel Rubber Band render jobs
    render_meta = []
    jobs = []
    for p in passages:
        a = max(0.0, p["start"] - pad_s)
        lead = p["start"] - a
        src0 = p["src"] - lead * p["ratio"]
        if src0 < 0.0:
            a += -src0 / p["ratio"]
            lead = p["start"] - a
            src0 = 0.0
        dur = (p["end"] - p["start"]) + lead + pad_s
        render_meta.append(a)
        jobs.append(
            {
                "y": src_audio[p["track"]],
                "sr": SR_RENDER,
                "src_time": src0,
                "dur_out": dur,
                "ratio": p["ratio"],
                "semis": p["semis"],
                "context_s": 0.25,
                "fade_s": 0.008,
                "formant": formant,
            }
        )

    rendered = render_clips_parallel(jobs)
    for p, a, r in zip(passages, render_meta, rendered):
        p["a"] = a
        p["r"] = r

    hop, nfft = 512, 2048
    fps_a = SR_RENDER / hop
    Mt = stft_mag(target, n_fft=nfft, hop=hop)
    F = Mt.shape[1]
    e_t = (Mt * Mt).sum(axis=0) + 1e-6
    med_e = float(np.median(e_t)) + 1e-9

    K = len(passages)
    score = np.full((K + 1, F), -np.inf, dtype=np.float64)
    score[K] = 0.0

    for k, p in enumerate(passages):
        f0 = int(round(p["a"] * fps_a))
        if f0 >= F:
            continue
        R = stft_mag(p["r"], n_fft=nfft, hop=hop)
        f1 = min(F, f0 + R.shape[1])
        R = R[:, : f1 - f0]
        if R.shape[1] == 0:
            continue
        c0 = max(0, int(round(p["start"] * fps_a)) - f0)
        c1 = max(c0 + 1, min(R.shape[1], int(round(p["end"] * fps_a)) - f0))
        core = slice(c0, c1)
        Mc = Mt[:, f0:f1]
        g = max(0.0, float((Mc[:, core] * R[:, core]).sum() / ((R[:, core] ** 2).sum() + 1e-9)))
        p["gain"] = g
        ex = 1.0 - ((Mc - g * R) ** 2).sum(axis=0) / e_t[f0:f1]
        ex = np.maximum(ex, -1.0)
        ex = np.convolve(ex, np.ones(3) / 3.0, mode="same")
        w = np.sqrt(np.minimum(1.0, e_t[f0:f1] / med_e))
        s = ex * w
        s[core] += core_bonus
        score[k, f0:f1] = s

    # Viterbi over STFT frames
    V = score[:, 0].copy()
    back = np.zeros((K + 1, F), dtype=np.int32)
    for f in range(1, F):
        best = int(np.argmax(V))
        stay = V
        sw = V[best] - switch_cost
        choose = stay >= sw
        back[:, f] = np.where(choose, np.arange(K + 1), best)
        V = np.where(choose, stay, sw) + score[:, f]
        V[~np.isfinite(score[:, f])] = -np.inf

    path = np.zeros(F, dtype=np.int32)
    path[-1] = int(np.argmax(V))
    for f in range(F - 1, 0, -1):
        path[f - 1] = back[path[f], f]

    # Assemble with exact center-aligned equal-power crossfades (fixes HOP/2 shift!)
    mix = np.zeros(n_samples, dtype=np.float32)
    segs: list[dict] = []
    xf = int(round(0.015 * SR_RENDER))
    win = np.hanning(2 * xf + 1).astype(np.float32)
    win /= win.sum()

    # Map sample index -> nearest STFT frame center (center=True -> frame f sits at f * hop)
    sample_frames = np.clip((np.arange(n_samples) + hop // 2) // hop, 0, F - 1)

    for k in range(K):
        on = path == k
        if not on.any():
            continue
        m = on[sample_frames].astype(np.float32)
        m = np.sqrt(np.clip(np.convolve(m, win, mode="same"), 0.0, 1.0))
        p = passages[k]
        a = int(round(p["a"] * SR_RENDER))
        take = min(len(p["r"]), max(0, n_samples - a))
        if take > 0:
            mix[a : a + take] += p["gain"] * p["r"][:take] * m[a : a + take]

        idx = np.flatnonzero(on)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        for run in runs:
            s0 = max(0.0, (run[0] - 0.5) / fps_a)
            s1 = min(n_samples / SR_RENDER, (run[-1] + 0.5) / fps_a)
            if s1 - s0 < 0.04:
                continue
            src_s0 = max(0.0, p["src"] + (s0 - p["start"]) * p["ratio"])
            segs.append(
                {
                    "layer": "vocals",
                    "track": p["track"],
                    "start": round(s0, 3),
                    "end": round(s1, 3),
                    "src": round(src_s0, 3),
                    "semis": round(float(p["semis"]), 1),
                    "ratio": round(float(p["ratio"]), 4),
                    "gain": round(float(p["gain"]), 4),
                    "score": round(float(p.get("score", 0.0)), 3),
                    "words": p["words"],
                    "origin": "decoder",
                }
            )

    return mix, sorted(segs, key=lambda x: x["start"])


def decode_full_mashup(
    project: Project,
    *,
    max_time: float | None = None,
    prefer_stems: str = "consistent",
    render_stems: str = "best",
    formant: bool = True,
) -> dict:
    """Run both bed and vocal decoders, write unified cue sheet + mastered rebuild."""
    project.ensure_dirs()
    out_dir = project.decode_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    mash = project.mashup_track()
    if not mash:
        raise RuntimeError("No mashup track in project")
    bpm_m = precise_bpm(project, mash)

    print(f"[{project.name}] Decoding instrumental beds...", flush=True)
    beds = decode_beds(project, prefer_stems="htdemucs", max_time=max_time)
    print(f"  -> {len(beds)} bed cues", flush=True)

    print(f"[{project.name}] Decoding & audio-stitching vocals (stems={prefer_stems}, render={render_stems})...", flush=True)
    word_df, vocal_segs, vocal_mix = decode_vocals(
        project,
        prefer_stems=prefer_stems,
        render_stems=render_stems,
        max_time=max_time,
        formant=formant,
    )
    print(f"  -> {len(word_df)} words -> {len(vocal_segs)} stitched vocal cues", flush=True)

    # Render instrumental rebuild in parallel
    n_samples = len(vocal_mix)
    inst_target = load_layer(project, mash, "inst", sr=SR_RENDER, mono=True, include_drums=True, prefer_stems="htdemucs")[:n_samples]
    src_inst_cache: dict[str, np.ndarray] = {}
    inst_jobs = []
    for b in beds:
        t = b["track"]
        if t not in src_inst_cache:
            src_inst_cache[t] = load_layer(project, t, "inst", sr=SR_RENDER, mono=True, include_drums=True, prefer_stems="htdemucs")
        inst_jobs.append(
            {
                "y": src_inst_cache[t],
                "sr": SR_RENDER,
                "src_time": b["src"],
                "dur_out": max(0.05, b["end"] - b["start"]),
                "ratio": b["ratio"],
                "semis": b["semis"],
                "context_s": 0.25,
                "fade_s": 0.012,
                "formant": False,
            }
        )
    rendered_beds = render_clips_parallel(inst_jobs)
    inst_mix = np.zeros(n_samples, dtype=np.float32)
    for b, r in zip(beds, rendered_beds):
        a = int(round(b["start"] * SR_RENDER))
        take = min(len(r), max(0, n_samples - a))
        if take <= 0:
            continue
        g, ex = spectral_fit(inst_target[a : a + take], r[:take])
        b["gain"] = round(g, 4)
        b["fit"] = round(ex, 3)
        inst_mix[a : a + take] += g * r[:take]

    # Score vocal cues against target vocal stem
    voc_target = load_layer(project, mash, "vocals", sr=SR_RENDER, mono=True, prefer_stems=render_stems)[:n_samples]
    _, voc_ex = spectral_fit(voc_target, vocal_mix)
    _, inst_ex = spectral_fit(inst_target, inst_mix)

    # Combine & write unified artifacts
    cues = []
    for idx_c, c in enumerate(sorted([*vocal_segs, *beds], key=lambda x: (x["layer"], x["start"])), 1):
        cues.append(
            {
                "id": idx_c,
                "layer": c["layer"],
                "track": c["track"],
                "start": float(c["start"]),
                "end": float(c["end"]),
                "src": float(c["src"]),
                "semis": float(c["semis"]),
                "ratio": float(c["ratio"]),
                "gain_db": 0.0,
                "auto_gain": float(c.get("gain", 1.0)),
                "fit": float(c.get("fit", 0.0)),
                "score": float(c.get("score", 0.0)),
                "words": c.get("words", ""),
                "muted": False,
                "origin": "unified-decoder",
            }
        )

    word_df.to_csv(out_dir / "vocals_words.csv", index=False)
    pd.DataFrame(vocal_segs).to_csv(out_dir / "vocals_stitched.csv", index=False)
    pd.DataFrame(beds).to_csv(out_dir / "beds.csv", index=False)
    (out_dir / "cues.json").write_text(json.dumps({"cues": cues}, indent=2), encoding="utf-8")

    # Mastered rebuild + A/B compare
    master = mix_and_master(vocal_mix, inst_mix, sr=SR_RENDER, duck_db=2.0)
    full_orig = load_layer(project, mash, "full", sr=SR_RENDER, mono=True)[:n_samples]
    full_orig_n = full_orig * (0.9 / (float(np.max(np.abs(full_orig))) + 1e-9))

    sf.write(str(out_dir / "reconstruction.wav"), master, SR_RENDER)
    sf.write(str(out_dir / "vocals_rebuild.wav"), vocal_mix * (0.9 / (float(np.max(np.abs(vocal_mix))) + 1e-9)), SR_RENDER)
    sf.write(str(out_dir / "ab_compare.wav"), np.stack([full_orig_n, master], axis=1), SR_RENDER)

    summary = {
        "project": project.name,
        "mashup": mash,
        "bpm": round(bpm_m, 3),
        "n_words": len(word_df),
        "n_unassigned_words": int((word_df["track"] == "").sum()),
        "n_vocal_cues": len(vocal_segs),
        "n_bed_cues": len(beds),
        "vocal_explained": round(voc_ex, 4),
        "inst_explained": round(inst_ex, 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
