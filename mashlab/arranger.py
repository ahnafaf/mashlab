"""DJ Earworm-style Rhythm-Locked, Word-Chopped, Multi-Layer 2026 Mashup Arranger.

Fixes speed whiplash & off-beat half-time vocals:
  1. Exact Master-Beat Phase Math: computes `phase_master_beats = ((word_start - downbeat) / ratio) / master_bd`
     so half-time / double-time tracks NEVER land off-beat by 2x!
  2. Speed-Matched Vocal Tiers (default 122 BPM sweet spot where 11+ top 2026 hits sit within ±10%):
     - TIER A (Groove Singers, 0.88 <= ratio <= 1.15, matched syllable pace): carry full
       overlapping 2–4 bar vocal melodies & verses at one unified rhythmic pulse!
     - TIER B (Half-Time Ballads): grouped intentionally together in the stripped-back
       half-time Bridge where slow soaring vocals shine!
     - WORD CHOPS (ALL 25 songs at natural ~1.0x speed, zero chipmunk/sludge!): crisp 1-to-2-word
       phoneme-aligned vocal hits fired on exact 1-beat / 1/2-beat Earworm chop patterns
       in the Intro, Choruses, and Final Chorus!
  3. Multi-Layer Stereo Wall with Overlapping Fades & Throw Echoes:
     - Lanes 0–1 (Center ±0.10): Overlapping lead vocal relay & rapid-fire Earworm word chops
       with smooth 0.35s fade-outs + tempo-synced echo throws running past each other.
     - Lane 2 (Left -0.52): Rhythmic 1–2 beat chopped hook answers & echoes (carved EQ, never muddy).
     - Lane 3 (Right +0.52): Syncopated call-and-response vocal stabs & chops.
     - Lane 4 (Wide ±0.72): Lush LP-filtered sustained vocal choir swells (`fade_in=0.45s, fade_out=0.75s`).
     - Lane 5 (Ping-Pong L/R): Accelerating stutter risers into every major drop.
     - 5-Layer Crossfaded Hybrid Beds: dual-stacked drums + sub bass + dual L/R stereo synths/guitars.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .audio import SR_ANALYSIS, load_audio
from .lyrics import STOPWORDS, load_scribe_words, tokenize
from .project import Project
from .tempo import load_beats, precise_bpm

HANGING_END_WORDS = {
    "i", "and", "but", "the", "a", "an", "to", "of", "in", "or", "if",
    "that", "cause", "so", "with", "for", "my", "your", "youre", "im", "we", "they", "he", "she",
}

CHOP_POWER_WORDS = {
    "love", "heart", "night", "time", "baby", "down", "fall", "feel", "light", "alone",
    "texas", "dracula", "ophelia", "friends", "golden", "ordinary", "boston", "stateside",
    "folded", "drop", "dead", "sun", "midnight", "dance", "floor", "run", "fire", "dream",
    "dreams", "smile", "mind", "eyes", "kiss", "stay", "gone", "man", "need", "her", "you",
    "bad", "good", "wild", "crazy", "true", "risk", "all", "tonight", "forever", "sky",
    "touch", "hold", "close", "sweet", "dark", "darkness", "cold", "hot", "free", "high",
}


def _rhyme_tail(word: str) -> str:
    w = re.sub(r"[^a-z]", "", word.lower())
    if len(w) <= 2:
        return w
    w_norm = re.sub(r"igh(t?)$", r"ai\1", w)
    w_norm = re.sub(r"ee$", "i", w_norm)
    w_norm = re.sub(r"ow$", "o", w_norm)
    m = re.search(r"[aeiouy]+[^aeiouy]*$", w_norm)
    return m.group(0) if m else w_norm[-3:]


def _ends_sentence(text: str) -> bool:
    return bool(re.search(r"[.?!,]$", text.strip()))


def _trim_hanging_words(seg: list[dict]) -> list[dict]:
    out = list(seg)
    while len(out) > 3 and out[-1]["tok"] in HANGING_END_WORDS:
        out.pop()
    return out


def extract_vocal_phrases(project: Project, tracks: list[str] | None = None) -> list[dict]:
    """Extract BOTH clean melodic vocal phrases AND punchy 1-2 word rhythmic Earworm chops,
    storing exact raw `downbeat_offset_s` so master-beat phase is ALWAYS exact regardless of
    half-time / double-time octave ratio!
    """
    tlist = tracks if tracks is not None else project.source_tracks()
    meta = project.track_id_map()
    all_phrases: list[dict] = []
    all_chops: list[dict] = []

    for track in tlist:
        lpath = project.lyrics_dir / f"{track}.json"
        bpath = project.beats_dir / f"{track}.json"
        if not lpath.exists() or not bpath.exists():
            continue

        words = load_scribe_words(lpath)
        if not words:
            continue

        bdata = load_beats(project, track)
        downs = np.asarray(bdata.get("downbeats", []), dtype=np.float64)
        src_bpm = precise_bpm(project, track)
        src_bd = 60.0 / max(40.0, src_bpm)

        vp = project.vocal_stem_path(track, prefer="best")
        y, sr = load_audio(vp, sr=SR_ANALYSIS, mono=True)
        track_rms = float(np.sqrt(np.mean(y * y))) + 1e-9
        title_toks = set(tokenize(meta.get(track, {}).get("title", ""))) - STOPWORDS

        # --- A. Extract crisp 1-word & 2-word Earworm rhythmic chops ---
        best_chop_for_tok: dict[str, dict] = {}
        for idx, w in enumerate(words):
            for span_len in (1, 2):
                if idx + span_len > len(words):
                    continue
                sub = words[idx : idx + span_len]
                toks = [x["tok"] for x in sub]
                if not any((tk in CHOP_POWER_WORDS or tk in title_toks) for tk in toks):
                    continue
                s0, s1 = float(sub[0]["s"]), float(sub[-1]["e"])
                dur = s1 - s0
                if dur < 0.16 or dur > 0.85:
                    continue
                if span_len == 2 and (sub[1]["s"] - sub[0]["e"]) > 0.15:
                    continue
                i0, i1 = max(0, int(s0 * sr)), min(len(y), int(s1 * sr))
                if i1 - i0 < 256:
                    continue
                rms = float(np.sqrt(np.mean(y[i0:i1] ** 2)))
                if rms < max(0.04, track_rms * 0.75):
                    continue
                key_txt = " ".join(toks)
                level_db = round(float(np.clip(20.0 * math.log10(0.155 / max(rms, 1e-4)), -5.0, 6.5)), 1)
                entry = {
                    "track": track,
                    "title": meta.get(track, {}).get("title", track),
                    "artist": meta.get(track, {}).get("artist", ""),
                    "src_start": round(max(0.0, s0 - 0.025), 3),
                    "src_end": round(min(len(y) / sr, s1 + 0.12), 3),
                    "word_dur": round(dur, 3),
                    "text": " ".join(x["text"] for x in sub),
                    "tok": key_txt,
                    "has_title": bool(set(toks) & title_toks),
                    "rms": round(rms, 4),
                    "level_db": level_db,
                    "rhyme": _rhyme_tail(toks[-1]),
                }
                if key_txt not in best_chop_for_tok or rms > best_chop_for_tok[key_txt]["rms"]:
                    best_chop_for_tok[key_txt] = entry
        all_chops.extend(best_chop_for_tok.values())

        # --- B. Extract clean breath/punctuation-bounded melodic lines & 2-line passages ---
        lines: list[list[dict]] = []
        cur: list[dict] = [words[0]]
        for w in words[1:]:
            gap = w["s"] - cur[-1]["e"]
            prev_punct = _ends_sentence(cur[-1]["text"])
            cur_beats = (cur[-1]["e"] - cur[0]["s"]) / src_bd
            if gap >= 0.34 or (prev_punct and gap >= 0.12 and cur_beats >= 1.8):
                lines.append(_trim_hanging_words(cur))
                cur = [w]
            else:
                cur.append(w)
        if cur:
            lines.append(_trim_hanging_words(cur))

        cand_segs: list[list[dict]] = []
        for idx, seg in enumerate(lines):
            cand_segs.append(seg)
            if idx + 1 < len(lines):
                nxt = lines[idx + 1]
                bridge_gap = nxt[0]["s"] - seg[-1]["e"]
                pair_beats = (nxt[-1]["e"] - seg[0]["s"]) / src_bd
                if 0.0 <= bridge_gap <= 0.55 and 3.5 <= pair_beats <= 12.0:
                    cand_segs.append(_trim_hanging_words(seg + nxt))

        norm_counts = Counter(" ".join(w["tok"] for w in seg) for seg in lines if len(seg) >= 2)

        for seg in cand_segs:
            if len(seg) < 2:
                continue
            s0, s1 = float(seg[0]["s"]), float(seg[-1]["e"])
            dur_s = s1 - s0
            dur_beats = dur_s / src_bd
            if dur_s < 0.65 or dur_beats < 1.2 or dur_beats > 13.0:
                continue

            i0, i1 = max(0, int(s0 * sr)), min(len(y), int(s1 * sr))
            if i1 - i0 < 512:
                continue
            seg_rms = float(np.sqrt(np.mean(y[i0:i1] ** 2)))
            rel_energy = seg_rms / track_rms
            if rel_energy < 0.50 or seg_rms < 0.028:
                continue

            # Store RAW signed seconds offset from nearest Beat This! downbeat (octave-exact!)
            if len(downs) > 0:
                idx_db = int(np.argmin(np.abs(downs - s0)))
                downbeat_off_s = float(s0 - downs[idx_db])
            else:
                downbeat_off_s = 0.0

            toks = [w["tok"] for w in seg]
            norm_str = " ".join(toks)
            text_str = " ".join(w["text"] for w in seg)
            reps = max(
                norm_counts.get(norm_str, 0),
                max(
                    (
                        norm_counts.get(" ".join(w["tok"] for w in half), 0)
                        for half in (seg[: len(seg) // 2], seg[len(seg) // 2 :])
                        if len(half) >= 2
                    ),
                    default=0,
                ),
            )
            has_title = bool(title_toks and (set(toks) & title_toks))
            keywords = [tk for tk in toks if len(tk) >= 3 and tk not in STOPWORDS]
            is_hook = reps >= 2 or has_title
            wps = len(seg) / max(0.3, dur_s)

            ideal_len = 1.0 - min(1.0, abs(dur_beats - 4.5) / 7.0)
            hook_bonus = 24.0 if reps >= 2 else 0.0
            title_bonus = 24.0 if has_title else 0.0
            energy_sc = min(24.0, rel_energy * 14.0)
            phrase_score = round(hook_bonus + title_bonus + energy_sc + 28.0 * ideal_len, 1)
            gain_db = round(float(np.clip(20.0 * math.log10(0.15 / max(seg_rms, 1e-4)), -5.5, 6.5)), 1)

            punch_w = max(seg, key=lambda w: (w["tok"] not in STOPWORDS, w["e"] - w["s"]))
            all_phrases.append(
                {
                    "track": track,
                    "title": meta.get(track, {}).get("title", track),
                    "artist": meta.get(track, {}).get("artist", ""),
                    "src_start": round(max(0.0, s0 - 0.05), 3),
                    "src_end": round(min(len(y) / sr, s1 + 0.42), 3),
                    "word_start": round(s0, 3),
                    "word_end": round(s1, 3),
                    "downbeat_off_s": round(downbeat_off_s, 4),
                    "punch_start": round(max(0.0, float(punch_w["s"]) - 0.02), 3),
                    "punch_end": round(float(punch_w["e"]) + 0.04, 3),
                    "punch_word": punch_w["text"],
                    "dur_beats": round(dur_beats, 2),
                    "wps": round(wps, 2),
                    "text": text_str,
                    "n_words": len(seg),
                    "is_hook": is_hook,
                    "repeats": reps,
                    "has_title": has_title,
                    "rel_energy": round(rel_energy, 2),
                    "seg_rms": round(seg_rms, 4),
                    "level_db": gain_db,
                    "rhyme": _rhyme_tail(toks[-1]),
                    "keywords": keywords[:8],
                    "quality": phrase_score,
                }
            )

    best_by_key: dict[tuple[str, str], dict] = {}
    for p in all_phrases:
        k = (p["track"], " ".join(tokenize(p["text"])))
        if k not in best_by_key or p["rel_energy"] > best_by_key[k]["rel_energy"]:
            best_by_key[k] = p
    deduped = sorted(best_by_key.values(), key=lambda x: (x["track"], x["src_start"]))

    (project.analysis_dir / "vocal_phrases.json").write_text(
        json.dumps(deduped, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (project.analysis_dir / "vocal_chops.json").write_text(
        json.dumps(all_chops, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return deduped


def _nearest_phase_landing(
    cursor_t: float,
    phase_master_beats: float,
    lead_trim_master_beats: float,
    bd: float,
    min_gap: float = -0.35,
    max_gap: float = 0.35,
    step_beats: float = 2.0,
) -> float | None:
    offset_beats = phase_master_beats - lead_trim_master_beats
    k_lo = math.floor(((cursor_t + min_gap) / bd - offset_beats) / step_beats)
    for k in range(k_lo, k_lo + 4):
        v_start = (k * step_beats + offset_beats) * bd
        gap = v_start - cursor_t
        if min_gap <= gap <= max_gap and v_start >= 0.0:
            return v_start
    return None


def build_phase_locked_arrangement(
    project: Project,
    plan: dict,
    phrases: list[dict] | None = None,
) -> dict:
    """Build a speed-locked, Earworm-chopped, multi-layer 2026 mashup with ZERO slow-vs-fast whiplash!"""
    master_bpm = float(plan["master_bpm"])
    master_key = str(plan["master_key"])
    bd = 60.0 / master_bpm
    bar_s = 4.0 * bd

    compat_by_t = {c["track"]: c for c in plan.get("compatibility", [])}
    top_beds = sorted(plan.get("compatibility", []), key=lambda x: -x["bed_score"])
    if not top_beds:
        return {"master_bpm": master_bpm, "master_key": master_key, "cues": []}

    if phrases is None:
        pp = project.analysis_dir / "vocal_phrases.json"
        phrases = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else extract_vocal_phrases(project)
    cp_path = project.analysis_dir / "vocal_chops.json"
    chops_raw = json.loads(cp_path.read_text(encoding="utf-8")) if cp_path.exists() else []

    # Separate songs into STRICT speed-matched tiers so slow ballads NEVER clash with fast pop!
    #   - TIER A (Pocket Groove): 0.88 <= ratio <= 1.15 AND true native BPM in 105..138 (NOT half-time!)
    #   - TIER B (Half-Time Dreamy Bridge): tracks with native BPM <= 90 or >= 150 (used together in Bridge!)
    #   - WORD CHOPS: ALL 25 songs chopped into punchy 1-2 word hits at NATURAL speed (~0.96–1.06x)!
    tier_a_tracks: set[str] = set()
    tier_b_bridge_tracks: set[str] = set()
    for t, c in compat_by_t.items():
        sb = float(c["bpm"])
        r = float(c["rec_ratio"])
        if 102.0 <= sb <= 136.0 and 0.88 <= r <= 1.19 and abs(int(c["rec_semis"])) <= 4:
            tier_a_tracks.add(t)
        elif abs(int(c["rec_semis"])) <= 4:
            tier_b_bridge_tracks.add(t)

    # Enrich phrases with EXACT master-beat phase (fixes the 2x half-time bug!) & effective word rate
    enriched: list[dict] = []
    for p in phrases:
        c = compat_by_t.get(p["track"])
        if not c:
            continue
        semis = int(c["rec_semis"])
        ratio = float(c["rec_ratio"])
        if abs(semis) > 4:
            continue
        # For Tier B tracks in the Bridge, clamp extreme stretch so vocals stay silky natural
        eff_ratio = ratio
        if p["track"] in tier_b_bridge_tracks:
            eff_ratio = float(np.clip(ratio, 0.84, 1.18))

        out_dur = (p["src_end"] - p["src_start"]) / eff_ratio
        word_dur = (p["word_end"] - p["word_start"]) / eff_ratio
        eff_wps = p["n_words"] / max(0.3, word_dur)

        # EXACT octave-safe master-beat phase!
        db_off_s = float(p.get("downbeat_off_s", 0.0))
        phase_master_beats = ((db_off_s / eff_ratio) / bd + 1.0) % 4.0 - 1.0
        lead_trim_master_beats = ((p["word_start"] - p["src_start"]) / eff_ratio) / bd

        pitch_fit = max(0.0, 1.0 - max(0, abs(semis) - 1) * 0.18)
        tempo_fit = max(0.0, 1.0 - abs(math.log2(eff_ratio)) * 2.2)
        # Reward consistent upbeat pop vocal cadence (~2.4–3.6 words/s) in Tier A!
        cadence_fit = max(0.0, 1.0 - abs(eff_wps - 3.0) / 2.2)
        nat_score = p["quality"] * (0.45 + 0.30 * pitch_fit + 0.25 * tempo_fit) * (0.70 + 0.30 * cadence_fit)

        enriched.append(
            {
                **p,
                "rec_semis": semis,
                "rec_ratio": round(eff_ratio, 4),
                "out_dur": out_dur,
                "word_dur": word_dur,
                "out_beats": word_dur / bd,
                "eff_wps": round(eff_wps, 2),
                "phase_master_beats": round(phase_master_beats, 3),
                "lead_trim_master_beats": round(lead_trim_master_beats, 3),
                "tier": "A" if p["track"] in tier_a_tracks else "B",
                "naturalness": round(nat_score, 2),
            }
        )

    # Enrich 1–2 word Earworm chops (played at NATURAL speed 0.94..1.08x so EVERY chop feels crisp & rhythmic!)
    chops: list[dict] = []
    for ch in chops_raw:
        c = compat_by_t.get(ch["track"])
        if not c or abs(int(c["rec_semis"])) > 4:
            continue
        r_nat = float(np.clip(float(c["rec_ratio"]), 0.94, 1.08))
        chops.append(
            {
                **ch,
                "rec_semis": int(c["rec_semis"]),
                "rec_ratio": round(r_nat, 4),
                "out_dur": (ch["src_end"] - ch["src_start"]) / r_nat,
            }
        )
    chops.sort(key=lambda x: (-(1 if x["has_title"] else 0), -x["rms"]))

    def find_bed(prefix: str, fallback_idx: int) -> dict:
        for b in top_beds:
            if b["track"].startswith(prefix):
                return b
        return top_beds[min(fallback_idx, len(top_beds) - 1)]

    # Beds chosen strictly from tight-tempo groove tracks (all within ±8% of 122 BPM!)
    bed_drac = find_bed("05_", 0)      # Dracula (115 BPM -> x1.06)
    bed_ophelia = find_bed("09_", 1)   # Fate of Ophelia (124 BPM -> x0.98)
    bed_man = find_bed("02_", 2)       # Man I Need (119 BPM -> x1.025)
    bed_state = find_bed("14_", 5)     # Stateside (123.4 BPM -> x0.99 — crisp club drums!)
    bed_opal = find_bed("11_", 3)      # Opalite (125 BPM -> x0.98)
    bed_texas = find_bed("01_", 6)     # Choosin' Texas (112 BPM -> x1.09)
    bed_drop = find_bed("17_", 7)      # Drop Dead (130 BPM -> x0.94)
    bed_folded = find_bed("10_", 4)    # Folded (68/136 BPM -> x0.90 — dreamy half-time bridge!)

    def bed_downbeat(track: str, frac: float = 0.25) -> float:
        bpath = project.beats_dir / f"{track}.json"
        if bpath.exists():
            downs = load_beats(project, track).get("downbeats", [])
            if len(downs) > 12:
                idx = min(len(downs) - 9, max(4, int(len(downs) * frac)))
                return float(downs[idx])
        return 30.0

    def by_prefix(prefixes: list[str]) -> set[str]:
        return {t for t in compat_by_t if any(t.startswith(p) for p in prefixes)}

    # 8-section Earworm arc:
    # - Intro: 8 bars of PURE DJ EARWORM RHYTHMIC WORD-CHOP COLLAGE (16+ artists in 15 seconds!)
    # - Verse 1 & Chorus 1: Tight Tier-A groove singers (112–125 BPM, ALL within ±9% of 122 BPM!)
    #   + rhythmic syncopated word-chop layers on Left & Right!
    # - Verse 2 & Chorus 2: Second wave of Tier-A singers + overlapping chop echoes!
    # - Bridge: Intentional HALF-TIME dreamy ballad section (Tier-B slow singers together!)
    # - Final Chorus: ALL-STAR EARWORM CHOP + HOOK WALL OF SOUND!
    sections = [
        {
            "name": "Intro Chop Collage",
            "bars": 8,
            "style": "chop_intro",
            "riser": True,
            "stems": [
                ("other", bed_drac, 0, 8.5, 0.22, -2.5, -0.32, 0.8, 1.2, None),
                ("other", bed_opal, 2, 8.0, 0.28, -5.0, +0.35, 1.2, 1.0, 300.0),
                ("bass", bed_drac, 2, 7.5, 0.22, -2.2, 0.0, 0.6, 0.3, None),
                ("drums", bed_state, 4, 7.5, 0.28, -1.8, 0.0, 0.2, 0.2, None),
            ],
            "cast": tier_a_tracks,
        },
        {
            "name": "Verse 1",
            "bars": 16,
            "style": "verse",
            "riser": True,
            "stems": [
                ("drums", bed_man, 0, 8.5, 0.25, -1.8, 0.0, 0.05, 0.8, None),
                ("drums", bed_state, 4, 15.5, 0.30, -5.0, 0.0, 0.8, 0.25, 350.0),
                ("bass", bed_man, 0, 8.5, 0.25, -2.2, 0.0, 0.08, 0.8, None),
                ("other", bed_man, 0, 9.0, 0.25, -3.0, -0.35, 0.15, 1.5, None),
                ("other", bed_texas, 4, 15.5, 0.28, -4.5, +0.38, 1.4, 1.0, 280.0),
                ("drums", bed_ophelia, 8, 15.5, 0.25, -1.5, 0.0, 0.6, 0.25, None),
                ("bass", bed_texas, 8, 15.5, 0.25, -2.2, 0.0, 0.6, 0.25, None),
                ("other", bed_ophelia, 8, 16.0, 0.25, -3.0, -0.35, 1.2, 1.2, None),
            ],
            "cast": by_prefix(["02_", "01_", "05_", "06_", "16_"]) & tier_a_tracks,
        },
        {
            "name": "Chorus 1",
            "bars": 16,
            "style": "chorus",
            "riser": False,
            "stems": [
                ("drums", bed_state, 0, 16.5, 0.30, -1.2, 0.0, 0.03, 1.0, None),
                ("drums", bed_drac, 4, 16.5, 0.45, -3.5, 0.0, 0.6, 1.0, 250.0),
                ("bass", bed_drac, 0, 16.5, 0.24, -1.5, 0.0, 0.03, 1.0, None),
                ("other", bed_drac, 0, 10.0, 0.24, -2.5, -0.38, 0.05, 1.8, None),
                ("other", bed_man, 0, 9.0, 0.48, -4.5, +0.42, 0.8, 1.8, 280.0),
                ("other", bed_ophelia, 8, 16.8, 0.45, -2.5, -0.38, 1.5, 1.5, None),
                ("other", bed_opal, 8, 16.8, 0.28, -4.5, +0.42, 1.5, 1.5, 320.0),
            ],
            "cast": by_prefix(["09_", "05_", "02_", "01_", "16_"]) & tier_a_tracks,
        },
        {
            "name": "Verse 2",
            "bars": 16,
            "style": "verse",
            "riser": True,
            "stems": [
                ("drums", bed_ophelia, 0, 8.5, 0.48, -1.8, 0.0, 0.3, 0.8, None),
                ("drums", bed_state, 8, 15.5, 0.50, -1.5, 0.0, 0.5, 0.25, None),
                ("drums", bed_drop, 8, 15.5, 0.30, -5.0, 0.0, 0.8, 0.25, 350.0),
                ("bass", bed_man, 0, 8.5, 0.48, -2.2, 0.0, 0.4, 0.8, None),
                ("bass", bed_drac, 8, 15.5, 0.45, -1.8, 0.0, 0.5, 0.25, None),
                ("other", bed_texas, 0, 9.0, 0.30, -3.5, -0.38, 1.0, 1.6, None),
                ("other", bed_man, 4, 15.5, 0.48, -3.5, +0.38, 1.4, 1.0, 260.0),
                ("other", bed_drac, 8, 16.0, 0.45, -3.2, -0.38, 1.2, 1.2, None),
            ],
            "cast": by_prefix(["14_", "11_", "13_", "17_", "07_", "04_"]) & tier_a_tracks,
        },
        {
            "name": "Chorus 2",
            "bars": 16,
            "style": "chorus",
            "riser": False,
            "stems": [
                ("drums", bed_drac, 0, 16.5, 0.24, -1.2, 0.0, 0.03, 1.2, None),
                ("drums", bed_state, 0, 16.5, 0.32, -3.5, 0.0, 0.3, 1.2, 320.0),
                ("bass", bed_ophelia, 0, 16.5, 0.26, -1.5, 0.0, 0.03, 1.2, None),
                ("other", bed_opal, 0, 9.5, 0.28, -2.5, -0.40, 0.08, 1.8, None),
                ("other", bed_drop, 0, 9.0, 0.30, -5.0, +0.40, 0.8, 1.8, 320.0),
                ("other", bed_drac, 8, 16.8, 0.48, -2.5, -0.40, 1.5, 1.6, None),
                ("other", bed_ophelia, 8, 16.8, 0.48, -4.0, +0.40, 1.5, 1.6, 280.0),
            ],
            "cast": tier_a_tracks,
        },
        {
            "name": "Half-Time Bridge",
            "bars": 8,
            "style": "bridge",
            "riser": True,
            "stems": [
                # Intentional dreamy half-time breakdown — ALL slow/ballad tracks shine together here!
                ("other", bed_folded, 0, 8.0, 0.28, -2.2, -0.35, 1.2, 1.2, None),
                ("other", bed_drac, 0, 8.0, 0.22, -4.5, +0.35, 1.5, 1.2, 320.0),
                ("bass", bed_folded, 0, 7.5, 0.28, -2.8, 0.0, 1.0, 0.4, None),
                ("drums", bed_ophelia, 4, 7.5, 0.50, -2.5, 0.0, 1.0, 0.25, None),
            ],
            "cast": tier_b_bridge_tracks,
        },
        {
            "name": "Final Chorus",
            "bars": 16,
            "style": "climax",
            "riser": False,
            "stems": [
                ("drums", bed_state, 0, 16.5, 0.30, -0.8, 0.0, 0.03, 1.2, None),
                ("drums", bed_drac, 0, 16.5, 0.45, -3.0, 0.0, 0.2, 1.2, 260.0),
                ("bass", bed_drac, 0, 16.5, 0.45, -1.2, 0.0, 0.03, 1.2, None),
                ("other", bed_drac, 0, 6.0, 0.45, -2.5, -0.42, 0.05, 1.8, None),
                ("other", bed_man, 0, 9.5, 0.48, -3.5, +0.42, 0.5, 1.8, 260.0),
                ("other", bed_ophelia, 5, 12.5, 0.45, -2.5, -0.42, 1.6, 1.8, None),
                ("other", bed_opal, 8, 16.8, 0.45, -3.0, +0.42, 1.6, 1.8, 280.0),
                ("other", bed_texas, 11, 16.8, 0.45, -3.5, -0.42, 1.6, 1.8, 260.0),
            ],
            "cast": tier_a_tracks,
        },
        {
            "name": "Outro",
            "bars": 6,
            "style": "outro",
            "riser": False,
            "stems": [
                ("other", bed_drac, 0, 6.0, 0.22, -2.5, -0.30, 1.0, 2.2, None),
                ("other", bed_folded, 0, 6.0, 0.28, -4.5, +0.30, 1.2, 2.5, 280.0),
                ("bass", bed_drac, 0, 4.0, 0.22, -3.0, 0.0, 0.5, 1.5, None),
                ("drums", bed_man, 0, 2.0, 0.25, -3.5, 0.0, 0.2, 1.2, None),
            ],
            "cast": tier_a_tracks,
        },
    ]

    cues: list[dict] = []
    cid = 1
    used_lead_phrases: set[tuple[str, float]] = set()
    used_track_tokens: dict[str, list[set[str]]] = {}
    used_track_times: dict[str, list[tuple[float, float]]] = {}
    track_use_count: Counter = Counter()
    last_track: str | None = None
    last_rhyme: str | None = None
    last_keywords: set[str] = set()

    kw_counts = Counter(kw for p in enriched for kw in set(p["keywords"]))
    top_themes = {k for k, _ in kw_counts.most_common(12)}

    # Curate rhythmic chop pool prioritizing distinct tracks & punchy recognizable words
    diverse_chops: list[dict] = []
    by_track_chops: dict[str, list[dict]] = {}
    for ch in chops:
        by_track_chops.setdefault(ch["track"], []).append(ch)
    for rnd in range(4):
        for t in sorted(by_track_chops):
            if rnd < len(by_track_chops[t]):
                diverse_chops.append(by_track_chops[t][rnd])

    wash_hooks = sorted(
        [p for p in enriched if p["tier"] == "A" and p["is_hook"] and p["out_beats"] >= 3.0 and abs(p["rec_semis"]) <= 3],
        key=lambda x: (-x["rel_energy"], -x["naturalness"]),
    )

    def add_pingpong_riser(riser_end_t: float, sec_name: str, riser_idx: int) -> float:
        nonlocal cid
        if not diverse_chops:
            return riser_end_t
        cand = diverse_chops[(riser_idx * 5) % len(diverse_chops)]
        riser_start_t = riser_end_t - 4.0 * bd
        hits = [
            (0.0, 0.90, -1.5, -0.55, 0.20),
            (1.0, 0.90, -0.5, +0.55, 0.20),
            (2.0, 0.48, +0.5, -0.65, 0.15),
            (2.5, 0.48, +1.0, +0.65, 0.15),
            (3.0, 0.48, +1.5, -0.35, 0.25),
            (3.5, 0.48, +2.2, 0.00, 0.48),
        ]
        for beat_off, dur_b, boost_db, pan_v, echo_v in hits:
            st = riser_start_t + beat_off * bd
            en = st + dur_b * bd
            cues.append(
                {
                    "id": cid,
                    "layer": "vocals",
                    "lane": 5,
                    "track": cand["track"],
                    "start": round(st, 3),
                    "end": round(en, 3),
                    "src": round(cand["src_start"], 3),
                    "semis": float(cand["rec_semis"]),
                    "ratio": float(cand["rec_ratio"]),
                    "gain_db": round(float(cand["level_db"]) + boost_db, 1),
                    "auto_gain": 1.0,
                    "formant": True,
                    "pan": pan_v,
                    "fade_in": 0.015,
                    "fade_out": 0.08,
                    "echo": echo_v,
                    "muted": False,
                    "words": f"⚡ {cand['text']}!",
                    "section": f"{sec_name} Riser",
                    "origin": "earworm-stutter",
                }
            )
            cid += 1
        return riser_start_t

    bar_cursor = 0
    vocal_cursor = 0.0
    lead_lane_toggle = 0
    chop_idx = 0
    wash_idx = 0
    riser_idx = 0

    for sec in sections:
        sec_start = bar_cursor * bar_s
        sec_bars = sec["bars"]
        sec_end = (bar_cursor + sec_bars) * bar_s
        cast = sec["cast"]

        # 1. Overlapping crossfaded 5-layer hybrid instrumental beds
        for stem_layer, binfo, b_rel0, b_rel1, frac, gdb, pan_v, fi, fo, hp in sec["stems"]:
            st_t = sec_start + b_rel0 * bar_s
            en_t = sec_start + b_rel1 * bar_s
            if en_t <= st_t + 0.1:
                continue
            semis = 0.0 if stem_layer == "drums" else float(binfo["rec_semis"])
            cues.append(
                {
                    "id": cid,
                    "layer": stem_layer,
                    "track": binfo["track"],
                    "start": round(st_t, 3),
                    "end": round(en_t, 3),
                    "src": round(bed_downbeat(binfo["track"], frac), 3),
                    "semis": semis,
                    "ratio": float(binfo["rec_ratio"]),
                    "gain_db": gdb,
                    "auto_gain": 1.0,
                    "pan": pan_v,
                    "fade_in": fi,
                    "fade_out": fo,
                    "hp_hz": hp,
                    "muted": False,
                    "section": sec["name"],
                    "origin": "earworm-hybrid-bed",
                }
            )
            cid += 1

        sec_vocal_limit = sec_end - 0.10
        if sec.get("riser"):
            sec_vocal_limit = add_pingpong_riser(sec_end, sec["name"], riser_idx) - 0.05
            riser_idx += 1
        elif sec["style"] == "outro":
            sec_vocal_limit = sec_end - 1.5 * bar_s

        # 2A. INTRO CHOP COLLAGE: Pure DJ Earworm rhythmic 1-to-2-beat word-chop sequence!
        #     (Every single word is played at natural ~1.0x speed, snapped DEAD ON the 122 BPM beat grid,
        #      alternating singers on beats 1, 2.5, 3, 4 with overlapping echoes!)
        if sec["style"] == "chop_intro" and diverse_chops:
            # Syncopated Earworm chop rhythm in beats from bar 1.0 to bar 7.0 (before riser):
            # [bar1: 0, 1.5, 2.5, 3.5] -> accelerates into 1-beat hits on bar 4–6!
            chop_beats = [
                4.0, 5.5, 7.0,
                8.0, 9.5, 10.5, 11.5,
                12.0, 13.0, 14.0, 15.0,
                16.0, 17.0, 18.0, 19.0,
                20.0, 21.0, 22.0, 23.0,
                24.0, 25.0, 26.0, 27.0,
            ]
            for ci, b_pos in enumerate(chop_beats):
                t_hit = sec_start + b_pos * bd
                if t_hit >= sec_vocal_limit - 0.25:
                    break
                ch = diverse_chops[chop_idx % len(diverse_chops)]
                chop_idx += 1
                lane_id = ci % 2
                pan_v = -0.22 if lane_id == 0 else +0.22
                dur = min(ch["out_dur"] + 0.12, 1.75 * bd)
                cues.append(
                    {
                        "id": cid,
                        "layer": "vocals",
                        "lane": lane_id,
                        "track": ch["track"],
                        "start": round(t_hit, 3),
                        "end": round(t_hit + dur, 3),
                        "src": round(ch["src_start"], 3),
                        "semis": float(ch["rec_semis"]),
                        "ratio": float(ch["rec_ratio"]),
                        "gain_db": float(ch["level_db"]),
                        "auto_gain": 1.0,
                        "formant": True,
                        "pan": pan_v,
                        "fade_in": 0.015,
                        "fade_out": 0.22,
                        "echo": 0.28,
                        "muted": False,
                        "words": f"✂ {ch['text']}",
                        "section": sec["name"],
                        "origin": "earworm-chop",
                    }
                )
                cid += 1
            vocal_cursor = sec_end
        else:
            # 2B. SPEED-LOCKED OVERLAPPING LEAD RELAY (Tier A for groove sections, Tier B for Bridge!)
            target_tier = "B" if sec["style"] == "bridge" else "A"
            vocal_cursor = max(vocal_cursor, sec_start)
            sec_uses: Counter = Counter()

            while vocal_cursor < sec_vocal_limit - 0.6:
                # In Final Chorus, mix 2-beat Earworm word-chop bursts between full chorus hooks!
                if sec["style"] == "climax" and (lead_lane_toggle % 3 == 2) and diverse_chops:
                    # Drop a 4-beat, 4-artist rapid-fire word-chop bar!
                    next_bar_t = math.ceil(vocal_cursor / (2.0 * bd)) * (2.0 * bd)
                    if next_bar_t + 4.0 * bd <= sec_vocal_limit + 0.2:
                        for k in range(4):
                            ch = diverse_chops[chop_idx % len(diverse_chops)]
                            chop_idx += 1
                            st_c = next_bar_t + k * bd
                            cues.append(
                                {
                                    "id": cid,
                                    "layer": "vocals",
                                    "lane": k % 2,
                                    "track": ch["track"],
                                    "start": round(st_c, 3),
                                    "end": round(st_c + min(ch["out_dur"] + 0.1, 1.4 * bd), 3),
                                    "src": round(ch["src_start"], 3),
                                    "semis": float(ch["rec_semis"]),
                                    "ratio": float(ch["rec_ratio"]),
                                    "gain_db": round(float(ch["level_db"]) + 0.8, 1),
                                    "auto_gain": 1.0,
                                    "formant": True,
                                    "pan": -0.25 if k % 2 == 0 else +0.25,
                                    "fade_in": 0.015,
                                    "fade_out": 0.20,
                                    "echo": 0.30,
                                    "muted": False,
                                    "words": f"✂ {ch['text']}",
                                    "section": sec["name"],
                                    "origin": "earworm-chop",
                                }
                            )
                            cid += 1
                        vocal_cursor = next_bar_t + 3.85 * bd
                        lead_lane_toggle += 1
                        continue

                best_pick = None
                for max_gap, allow_outside_cast in ((0.32, False), (0.75, False), (0.40, True), (1.00, True)):
                    best_sc = -1e9
                    for p in enriched:
                        # STRICT speed-tier matching: NEVER drop a slow half-time ballad into a fast groove!
                        if p["tier"] != target_tier:
                            continue
                        pkey = (p["track"], p["src_start"])
                        if pkey in used_lead_phrases:
                            continue
                        if any(
                            abs(p["src_start"] - s0) < 3.0 or (p["src_start"] < s1 and p["src_end"] > s0)
                            for s0, s1 in used_track_times.get(p["track"], [])
                        ):
                            continue
                        ptoks = set(tokenize(p["text"]))
                        if ptoks and any(
                            len(ptoks & prev_t) / max(1, min(len(ptoks), len(prev_t))) >= 0.65
                            for prev_t in used_track_tokens.get(p["track"], [])
                        ):
                            continue
                        in_cast = p["track"] in cast
                        if not allow_outside_cast and not in_cast:
                            continue

                        v_start = _nearest_phase_landing(
                            vocal_cursor,
                            p["phase_master_beats"],
                            p["lead_trim_master_beats"],
                            bd,
                            min_gap=-0.38,
                            max_gap=max_gap,
                            step_beats=2.0,
                        )
                        if v_start is None:
                            continue
                        v_end = v_start + p["out_dur"]
                        if v_start + p["word_dur"] > sec_vocal_limit + 0.30:
                            continue

                        gap = v_start - vocal_cursor
                        sc = p["naturalness"] - abs(gap - (-0.06)) * 45.0
                        if in_cast:
                            sc += 24.0
                        if sec["style"] in ("chorus", "climax"):
                            if p["is_hook"]:
                                sc += 28.0
                            if p["has_title"]:
                                sc += 22.0
                        elif sec["style"] == "verse":
                            if 3.2 <= p["out_beats"] <= 8.5:
                                sc += 18.0
                        if p["track"] == last_track:
                            sc -= 65.0
                        sc -= sec_uses[p["track"]] * 14.0
                        sc -= track_use_count[p["track"]] * 9.0
                        if last_rhyme and p["rhyme"] == last_rhyme and p["track"] != last_track:
                            sc += 18.0
                        if set(p["keywords"]) & last_keywords:
                            sc += 22.0
                        elif set(p["keywords"]) & top_themes:
                            sc += 8.0

                        if sc > best_sc:
                            best_sc = sc
                            best_pick = (p, v_start, v_end)
                    if best_pick is not None:
                        break

                if best_pick is None:
                    vocal_cursor += 1.0 * bd
                    continue

                p, v_start, v_end = best_pick
                used_lead_phrases.add((p["track"], p["src_start"]))
                used_track_tokens.setdefault(p["track"], []).append(set(tokenize(p["text"])))
                used_track_times.setdefault(p["track"], []).append((p["src_start"], p["src_end"]))
                sec_uses[p["track"]] += 1
                track_use_count[p["track"]] += 1
                last_track = p["track"]
                last_rhyme = p["rhyme"]
                last_keywords = set(p["keywords"])

                lane_id = lead_lane_toggle % 2
                lead_lane_toggle += 1
                cues.append(
                    {
                        "id": cid,
                        "layer": "vocals",
                        "lane": lane_id,
                        "track": p["track"],
                        "start": round(v_start, 3),
                        "end": round(min(sec_end + 0.75, v_end), 3),
                        "src": round(p["src_start"], 3),
                        "semis": float(p["rec_semis"]),
                        "ratio": float(p["rec_ratio"]),
                        "gain_db": float(p["level_db"]),
                        "auto_gain": 1.0,
                        "formant": True,
                        "pan": -0.08 if lane_id == 0 else +0.08,
                        "fade_in": 0.04,
                        "fade_out": 0.40,
                        "echo": 0.25 if sec["style"] in ("chorus", "climax", "bridge", "outro") else 0.14,
                        "muted": False,
                        "words": p["text"],
                        "section": sec["name"],
                        "origin": "earworm-lead",
                    }
                )
                cid += 1
                vocal_cursor = v_start + p["word_dur"]

        # 3. RHYTHMIC CHOP RESPONSE LAYERS (Lane 2 Left & Lane 3 Right!)
        #    Instead of clashing full sentences, fire crisp beat-locked 1-word / 2-word Earworm chops
        #    at natural ~1.0x speed on syncopated off-beats (Beat 3.0 Left, Beat 4.5 / Beat 1 Right!)
        if sec["style"] in ("verse", "chorus", "climax") and diverse_chops:
            step_bars = 1 if sec["style"] == "climax" else (2 if sec["style"] == "chorus" else 4)
            for b_off in range(0, sec_bars, step_bars):
                # Left rhythmic chop on Beat 2.5 (syncopated pocket!)
                ch_l = diverse_chops[chop_idx % len(diverse_chops)]
                chop_idx += 1
                tl = sec_start + (b_off * 4.0 + 2.5) * bd
                if tl < sec_vocal_limit:
                    cues.append(
                        {
                            "id": cid,
                            "layer": "vocals",
                            "lane": 2,
                            "track": ch_l["track"],
                            "start": round(tl, 3),
                            "end": round(tl + min(ch_l["out_dur"], 1.5 * bd), 3),
                            "src": round(ch_l["src_start"], 3),
                            "semis": float(ch_l["rec_semis"]),
                            "ratio": float(ch_l["rec_ratio"]),
                            "gain_db": round(float(ch_l["level_db"]) - 4.2, 1),
                            "auto_gain": 1.0,
                            "formant": True,
                            "pan": -0.55,
                            "fade_in": 0.02,
                            "fade_out": 0.28,
                            "hp_hz": 380.0,
                            "lp_hz": 4500.0,
                            "echo": 0.36,
                            "muted": False,
                            "words": f"[CHOP-L] {ch_l['text']}",
                            "section": sec["name"],
                            "origin": "earworm-chop-L",
                        }
                    )
                    cid += 1

                # Right rhythmic chop on Beat 4.0 (or Beat 1.0 of next bar!)
                if sec["style"] in ("chorus", "climax"):
                    ch_r = diverse_chops[chop_idx % len(diverse_chops)]
                    chop_idx += 1
                    tr = sec_start + (b_off * 4.0 + 3.5) * bd
                    if tr < sec_vocal_limit:
                        cues.append(
                            {
                                "id": cid,
                                "layer": "vocals",
                                "lane": 3,
                                "track": ch_r["track"],
                                "start": round(tr, 3),
                                "end": round(tr + min(ch_r["out_dur"], 1.5 * bd), 3),
                                "src": round(ch_r["src_start"], 3),
                                "semis": float(ch_r["rec_semis"]),
                                "ratio": float(ch_r["rec_ratio"]),
                                "gain_db": round(float(ch_r["level_db"]) - 4.2, 1),
                                "auto_gain": 1.0,
                                "formant": True,
                                "pan": +0.55,
                                "fade_in": 0.02,
                                "fade_out": 0.28,
                                "hp_hz": 420.0,
                                "lp_hz": 4800.0,
                                "echo": 0.38,
                                "muted": False,
                                "words": f"[CHOP-R] {ch_r['text']}",
                                "section": sec["name"],
                                "origin": "earworm-chop-R",
                            }
                        )
                        cid += 1

        # 4. WIDE SWELLING VOCAL CHOIR WASH (Lane 4, LP-filtered 3200 Hz, soft -6.5 dB, Tier-A speed-locked!)
        if sec["style"] in ("chorus", "climax", "outro") and wash_hooks:
            step_b = 4 if sec["style"] != "climax" else 2
            for b_off in range(0, sec_bars, step_b):
                wp = wash_hooks[wash_idx % len(wash_hooks)]
                wash_idx += 1
                st_t = sec_start + b_off * bar_s + (wp["phase_master_beats"] - wp["lead_trim_master_beats"]) * bd
                st_t = max(sec_start, st_t)
                en_t = min(sec_end + 1.0, st_t + min(wp["out_dur"], 3.5 * bar_s))
                if en_t - st_t < 1.2:
                    continue
                cues.append(
                    {
                        "id": cid,
                        "layer": "vocals",
                        "lane": 4,
                        "track": wp["track"],
                        "start": round(st_t, 3),
                        "end": round(en_t, 3),
                        "src": round(wp["src_start"], 3),
                        "semis": float(wp["rec_semis"]),
                        "ratio": float(wp["rec_ratio"]),
                        "gain_db": round(float(wp["level_db"]) - 6.8, 1),
                        "auto_gain": 1.0,
                        "formant": True,
                        "pan": -0.72 if (wash_idx % 2 == 0) else +0.72,
                        "fade_in": 0.45,
                        "fade_out": 0.78,
                        "hp_hz": 350.0,
                        "lp_hz": 3000.0,
                        "echo": 0.48,
                        "muted": False,
                        "words": f"[WASH] {wp['text']}",
                        "section": sec["name"],
                        "origin": "earworm-wash",
                    }
                )
                cid += 1

        bar_cursor += sec_bars

    total_dur = bar_cursor * bar_s
    ts_grid = np.arange(0.0, total_dur, 0.25)
    voc_layers = [sum(1 for c in cues if c["layer"] == "vocals" and c["start"] <= t < c["end"]) for t in ts_grid]
    bed_layers = [sum(1 for c in cues if c["layer"] != "vocals" and c["start"] <= t < c["end"]) for t in ts_grid]

    arrangement = {
        "master_bpm": master_bpm,
        "master_key": master_key,
        "n_bars": bar_cursor,
        "duration": round(total_dur, 2),
        "n_songs_featured": len({c["track"] for c in cues}),
        "n_vocal_cues": sum(1 for c in cues if c["layer"] == "vocals"),
        "n_bed_cues": sum(1 for c in cues if c["layer"] != "vocals"),
        "avg_simultaneous_vocals": round(float(np.mean(voc_layers)), 2),
        "peak_simultaneous_vocals": int(max(voc_layers)) if voc_layers else 0,
        "peak_simultaneous_total": int(max(v + b for v, b in zip(voc_layers, bed_layers))) if voc_layers else 0,
        "cues": cues,
    }
    (project.editor_dir / "cues_draft.json").write_text(
        json.dumps(arrangement, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return arrangement
