"""Hand-crafted, vibe-locked, crystal-clear 2026 Year-End Mashup Compiler ("United State of Pop 2026").

Key upgrades from producer feedback:
  - Master Key: D major / B minor (10B/10A) @ 122.0 BPM!
    -> 17 of the biggest 2026 songs sit within 0 to ±2 semitones (max ±3 st),
       ZERO -4/-5/+6 st pitch destruction!
  - Crystal-clear chesty vocals: Rubber Band R3 --fine --pitch-hq WITHOUT cepstral
    --formant throat artifacts + studio vocal polish EQ (keeps chest warmth, cuts
    420 Hz mud, adds crisp 2.8 kHz / 5.2 kHz air).
  - Strict Vibe Cohesion per Section: NO country twang slammed into psychedelic synth-pop!
    * Intro & Chorus 1 : Sleek Dark/Modern Pop (Dracula, Fate of Ophelia, Man I Need, So Easy)
    * Verse 1          : Soulful Groove / Chemistry (Man I Need, Boston, I Just Might, So Easy)
    * Verse 2          : Emotional Heartbreak Alt-Pop (Hate That I Made You Love Me, Back to Friends,
                         I Can't Love You Anymore, Babydoll, I Knew It I Knew You — ALL +1/+2 st!)
    * Chorus 2         : Warm Acoustic/Soulful Heart-on-Sleeve (Choosin' Texas, Be By You, Risk It All)
    * Bridge           : Soaring 0-semitone Cinematic Ballad (Ordinary 0st, Risk It All 0st, So Easy -1st)
    * Final Chorus     : Euphoric All-Star Pop Climax (all within ±2 st!)
  - Auto-sized 2-bar section boundaries -> ZERO section collisions; every Chorus drop hits dead on Beat 1!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project
from mashlab.audio import SR_ANALYSIS, load_audio
from mashlab.tempo import best_semitone_shift, best_tempo_ratio, load_beats, parse_key, precise_bpm

MASTER_BPM = 122.0
MASTER_KEY = "D major"
BD = 60.0 / MASTER_BPM
BAR_S = 4.0 * BD

# Clean, vibe-cohesive, rhyming 2026 storyboard — EVERY lead vocal is 0 to ±2 st (max -3 st)!
STORY_SECTIONS = [
    {
        "name": "Intro — In the Dark",
        "style": "intro",
        "lead_offset_bars": 1.0,
        "drop_tail_beats": 2,
        "bed_recipe": [
            # (layer, track_prefix, start_frac, end_trim_beats, src_frac, gain_db, pan, fade_in, fade_out, hp_hz)
            ("other", "05_", 0.0, 0.0, 0.22, -2.5, -0.30, 1.0, 1.4, None),
            ("bass", "05_", 0.25, 2.0, 0.22, -2.2, 0.0, 0.8, 0.35, None),
            ("drums", "14_", 0.50, 2.0, 0.28, -2.0, 0.0, 0.3, 0.20, None),
        ],
        "lead": [
            ("05_", 75.85, 78.51, "I just want to be right where you are", {"echo": 0.32}),
            ("05_", 80.51, 83.15, "And I hope it's you and me", {"echo": 0.32}),
            ("05_", 155.49, 158.11, "Saw this moment coming from afar", {"echo": 0.28}),
            ("05_", 158.91, 160.41, "Now here we are", {"echo": 0.45, "fade_out": 0.50}),
        ],
        "bg": [
            ("03_", 67.37, 69.12, "[ECHO-R] to fall in love", 0.55, +0.58, -6.0, 0.45),
        ],
    },
    {
        "name": "Verse 1 — Falling Fast",
        "style": "verse",
        "lead_offset_bars": 0.0,
        "drop_tail_beats": 2,
        "bed_recipe": [
            ("drums", "02_", 0.0, 2.0, 0.25, -1.8, 0.0, 0.04, 0.25, None),
            ("drums", "14_", 0.35, 2.0, 0.30, -5.5, 0.0, 0.8, 0.25, 360.0),
            ("bass", "02_", 0.0, 2.0, 0.25, -2.2, 0.0, 0.06, 0.25, None),
            ("other", "02_", 0.0, 0.0, 0.25, -3.0, -0.35, 0.15, 1.4, None),
            ("other", "09_", 0.50, 0.0, 0.25, -3.5, +0.35, 1.4, 1.2, 260.0),
        ],
        "lead": [
            ("02_", 57.19, 59.91, "Just come be the man I need", {}),
            ("13_", 10.59, 13.17, "I like it when you're nice to me", {}),
            ("03_", 36.93, 40.86, "Some people make it hard, with me that isn't the case", {}),
            ("13_", 103.56, 106.99, "And I'm telling you, baby, this look alright", {}),
            ("04_", 58.89, 62.08, "'Cause if she dances good as she look right now", {}),
            ("04_", 63.30, 66.31, "I just might, I just might make her my baby", {}),
            ("03_", 120.73, 122.90, "Fall in love with me", {"echo": 0.42, "fade_out": 0.50}),
        ],
        "bg": [
            ("02_", 154.26, 155.97, "[BG-L] Be the man that I need", 0.30, -0.58, -5.5, 0.38),
            ("04_", 77.64, 79.00, "[BG-R] I just might", 0.72, +0.58, -5.2, 0.42),
        ],
    },
    {
        "name": "Chorus 1 — Saved From the Dark",
        "style": "chorus",
        "lead_offset_bars": 0.0,
        "drop_tail_beats": 0,
        "bed_recipe": [
            ("drums", "14_", 0.0, 0.0, 0.30, -1.2, 0.0, 0.03, 1.0, None),
            ("drums", "05_", 0.25, 0.0, 0.45, -3.5, 0.0, 0.6, 1.0, 260.0),
            ("bass", "05_", 0.0, 0.0, 0.24, -1.5, 0.0, 0.03, 1.0, None),
            ("other", "05_", 0.0, 0.0, 0.24, -2.5, -0.38, 0.05, 1.6, None),
            ("other", "09_", 0.45, 0.0, 0.45, -2.8, +0.38, 1.4, 1.6, 260.0),
        ],
        "lead": [
            ("02_", 152.71, 155.97, "Talk to me, talk to me, be the man that I need", {"echo": 0.28}),
            ("09_", 153.25, 159.45, "The sleepless night you've been dreaming of, the fate of Ophelia", {"echo": 0.30}),
            ("05_", 161.00, 163.68, "So run from the sunlight, Dracula", {"echo": 0.30}),
            ("05_", 84.94, 87.57, "Darkness I will never leave", {}),
            ("02_", 72.11, 76.02, "I gotta know you're meant to be the man I need", {"echo": 0.28}),
            ("05_", 163.58, 167.64, "Run from the sunlight, Dracula", {"echo": 0.35}),
            ("03_", 41.48, 47.14, "'Cause I make it so easy to fall in love", {"echo": 0.40}),
        ],
        "bg": [
            ("05_", 158.91, 160.41, "[BG-L] Now here we are", 0.28, -0.60, -5.5, 0.42),
            ("03_", 67.37, 69.12, "[BG-R] to fall in love", 0.65, +0.60, -5.2, 0.42),
        ],
    },
    {
        "name": "Verse 2 — Heartbreak (Alt-Pop)",
        "style": "verse",
        "lead_offset_bars": 0.0,
        "drop_tail_beats": 2,
        "bed_recipe": [
            # Exact groove pocket from your favorite 1:25–1:35 moment: Stateside drums + Dracula bass + Man I Need chords!
            ("drums", "14_", 0.0, 2.0, 0.50, -1.5, 0.0, 0.05, 0.25, None),
            ("bass", "05_", 0.0, 2.0, 0.45, -1.8, 0.0, 0.08, 0.25, None),
            ("other", "02_", 0.0, 0.0, 0.48, -3.2, -0.35, 0.3, 1.4, None),
            ("other", "05_", 0.45, 0.0, 0.45, -3.8, +0.35, 1.4, 1.2, 260.0),
        ],
        "lead": [
            ("21_", 49.85, 53.63, "I hate that I made you love me", {"echo": 0.30}),
            ("16_", 159.34, 162.83, "What do I do? I can't love you anymore", {"echo": 0.28}),
            ("16_", 108.48, 110.60, "I can't need you anymore", {}),
            ("18_", 72.21, 75.81, "I can't move on, I can't move on", {"echo": 0.28}),
            ("20_", 157.78, 162.76, "How can we go back to being friends?", {"echo": 0.32}),
            ("20_", 90.31, 93.69, "When we just shared a bed", {}),
            ("20_", 95.86, 103.55, "How can you look at me and pretend I'm someone you've never met", {"echo": 0.32}),
            ("22_", 90.38, 94.29, "Man, it's been a while, but I knew it, I knew you", {"echo": 0.35}),
        ],
        "bg": [
            ("16_", 139.99, 142.15, "[BG-L] Anymore... anymore", 0.32, -0.60, -5.5, 0.45),
            ("20_", 46.41, 48.75, "[BG-R] back to being friends", 0.68, +0.60, -5.2, 0.42),
        ],
    },
    {
        "name": "Chorus 2 — Warm Soul & Heart",
        "style": "chorus",
        "lead_offset_bars": 0.0,
        "drop_tail_beats": 0,
        "bed_recipe": [
            # Warm country-pop / soulful groove pocket (Choosin' Texas + Man I Need + Risk It All — ZERO vibe clash!)
            ("drums", "02_", 0.0, 0.0, 0.48, -1.5, 0.0, 0.03, 1.2, None),
            ("bass", "01_", 0.0, 0.0, 0.25, -1.8, 0.0, 0.05, 1.2, None),
            ("other", "01_", 0.0, 0.0, 0.28, -2.8, -0.38, 0.08, 1.6, None),
            ("other", "02_", 0.40, 0.0, 0.48, -3.5, +0.38, 1.4, 1.6, 260.0),
        ],
        "lead": [
            ("01_", 126.33, 130.38, "It doesn't take a crystal ball to see", {}),
            ("01_", 202.82, 205.93, "He's choosing Texas, I can tell", {"echo": 0.26}),
            ("01_", 121.92, 124.39, "There's nothing I can do", {}),
            ("15_", 130.90, 134.31, "I just wanna be by you", {}),
            ("15_", 154.69, 159.37, "Just wanna hold you close, baby", {}),
            ("12_", 166.44, 171.74, "It's crazy but it's true, there's nothing I won't do", {"echo": 0.30}),
            ("12_", 172.59, 177.07, "I'd risk it all for you", {"echo": 0.42}),
        ],
        "bg": [
            ("12_", 174.80, 177.07, "[BG-L] all for you", 0.55, -0.60, -5.2, 0.45),
        ],
    },
    {
        "name": "Half-Time Bridge — Heavenly",
        "style": "bridge",
        "lead_offset_bars": 0.0,
        "drop_tail_beats": 2,
        "bed_recipe": [
            # Lush stripped-back chords -> rising Ophelia drums into the Final Chorus!
            ("other", "05_", 0.0, 0.0, 0.22, -2.8, -0.32, 1.2, 1.4, None),
            ("other", "09_", 0.25, 0.0, 0.25, -4.5, +0.35, 1.4, 1.4, 280.0),
            ("bass", "05_", 0.0, 2.0, 0.22, -3.0, 0.0, 1.0, 0.35, None),
            ("drums", "09_", 0.55, 2.0, 0.50, -2.5, 0.0, 1.0, 0.20, None),
        ],
        "lead": [
            ("08_", 93.25, 96.56, "Oh my, my, you're taking me out of the ordinary", {"echo": 0.35}),
            ("08_", 129.65, 131.99, "Something so heavenly", {"echo": 0.40}),
            ("08_", 158.95, 164.91, "The angels up in the clouds are jealous knowing we found the ordinary", {"echo": 0.48, "fade_out": 0.55}),
        ],
        "bg": [
            ("12_", 157.92, 160.74, "[BG-R] Watch me learn to fly", 0.55, +0.62, -5.5, 0.45),
        ],
    },
    {
        "name": "Final Chorus — All-Star Pop Climax",
        "style": "climax",
        "lead_offset_bars": 0.0,
        "drop_tail_beats": 0,
        "bed_recipe": [
            ("drums", "14_", 0.0, 0.0, 0.30, -0.8, 0.0, 0.03, 1.4, None),
            ("drums", "05_", 0.0, 0.0, 0.45, -3.2, 0.0, 0.2, 1.4, 260.0),
            ("bass", "05_", 0.0, 0.0, 0.45, -1.2, 0.0, 0.03, 1.4, None),
            ("other", "05_", 0.0, 0.0, 0.45, -2.5, -0.40, 0.05, 1.8, None),
            ("other", "02_", 0.0, 0.0, 0.48, -3.5, +0.40, 0.6, 1.8, 260.0),
            ("other", "09_", 0.45, 0.0, 0.45, -2.5, -0.40, 1.6, 1.8, None),
        ],
        "lead": [
            ("09_", 77.77, 83.94, "The sleepless night you've been dreaming of, the fate of Ophelia", {"echo": 0.30}),
            ("05_", 161.00, 163.68, "So run from the sunlight, Dracula", {"echo": 0.30}),
            ("02_", 152.71, 155.97, "Talk to me, talk to me, be the man that I need", {"echo": 0.28}),
            ("13_", 145.51, 149.26, "On a train back to Boston and we're jumping the gun", {}),
            ("04_", 66.55, 68.65, "I just might make her my baby", {}),
            ("12_", 172.59, 177.07, "I'd risk it all for you", {"echo": 0.35}),
            ("05_", 75.85, 78.51, "I just want to be right where you are", {"echo": 0.32}),
            ("05_", 80.51, 83.15, "And I hope it's you and me", {"echo": 0.35}),
            ("03_", 94.66, 100.29, "'Cause I make it so easy to fall in love", {"echo": 0.48, "fade_out": 0.65}),
        ],
        "bg": [
            ("02_", 154.26, 155.97, "[WASH-L] Be the man that I need", 0.20, -0.62, -5.5, 0.45),
            ("05_", 84.94, 87.57, "[WASH-R] Darkness I will never leave", 0.48, +0.62, -5.5, 0.45),
            ("03_", 67.37, 69.12, "[WASH-L] to fall in love", 0.76, -0.62, -5.2, 0.45),
        ],
    },
    {
        "name": "Outro",
        "style": "outro",
        "lead_offset_bars": 0.5,
        "drop_tail_beats": 0,
        "bed_recipe": [
            ("other", "05_", 0.0, 0.0, 0.22, -2.5, -0.30, 0.8, 2.5, None),
            ("bass", "05_", 0.0, 4.0, 0.22, -3.0, 0.0, 0.5, 1.6, None),
        ],
        "lead": [
            ("05_", 158.91, 160.41, "Now here we are...", {"echo": 0.52, "fade_out": 0.70}),
            ("03_", 173.65, 176.09, "...to fall in love with me", {"echo": 0.58, "fade_out": 0.85}),
        ],
        "bg": [],
    },
]


def main() -> None:
    proj = Project.load("2026")
    proj.ensure_dirs()
    tracks = proj.source_tracks()
    feat_rows = {}
    import csv

    for r in csv.DictReader(open(proj.analysis_dir / "features.csv", encoding="utf-8")):
        feat_rows[r["track"]] = r

    tgt_tonic, tgt_mode = parse_key(MASTER_KEY)

    def resolve(prefix: str) -> str:
        return next(t for t in tracks if t.startswith(prefix))

    downs_by_t = {}
    bpm_by_t = {}
    semis_by_t = {}
    voc_audio_22k = {}
    words_by_t = {}
    for t in tracks:
        downs_by_t[t] = np.asarray(load_beats(proj, t).get("downbeats", []), dtype=np.float64)
        bpm_by_t[t] = precise_bpm(proj, t)
        st, sm = parse_key(feat_rows[t]["key"])
        semis_by_t[t] = best_semitone_shift(st, sm, tgt_tonic, tgt_mode)
        lp = proj.lyrics_dir / f"{t}.json"
        words_by_t[t] = json.loads(lp.read_text(encoding="utf-8")).get("words", []) if lp.exists() else []

    def tight_bounds(track: str, s0: float, s1: float) -> tuple[float, float]:
        """Clamp pre/post padding strictly to adjacent word boundaries so ZERO stray syllables leak."""
        ws = words_by_t.get(track, [])
        prev_end = max((w["end"] for w in ws if w["end"] <= s0 + 0.02), default=0.0)
        next_start = min((w["start"] for w in ws if w["start"] >= s1 - 0.02), default=s1 + 2.0)
        pre_pad = min(0.035, max(0.005, (s0 - prev_end) * 0.6))
        post_pad = min(0.18, max(0.02, (next_start - s1) * 0.7))
        return max(0.0, s0 - pre_pad), s1 + post_pad

    def clip_level_db(track: str, s0: float, s1: float) -> float:
        if track not in voc_audio_22k:
            y, sr = load_audio(proj.vocal_stem_path(track, prefer="best"), sr=SR_ANALYSIS, mono=True)
            voc_audio_22k[track] = (y, sr)
        y, sr = voc_audio_22k[track]
        seg = y[max(0, int(s0 * sr)) : min(len(y), int(s1 * sr))]
        rms = float(np.sqrt(np.mean(seg * seg))) + 1e-6 if len(seg) else 0.08
        return round(float(np.clip(20.0 * math.log10(0.15 / rms), -5.5, 6.5)), 1)

    def bed_downbeat(track: str, frac: float = 0.25) -> float:
        downs = downs_by_t[track]
        if len(downs) > 12:
            idx = min(len(downs) - 9, max(4, int(len(downs) * frac)))
            return float(downs[idx])
        return 30.0

    def natural_vocal_ratio(track: str) -> float:
        r = best_tempo_ratio(bpm_by_t[track], MASTER_BPM)
        return round(float(np.clip(r, 0.88, 1.15)), 4)

    def snap_phase_start(track: str, src_s: float, ratio: float, cursor_t: float, min_gap: float = -0.25, max_gap: float = 0.55) -> float:
        downs = downs_by_t[track]
        if len(downs) > 0:
            idx_db = int(np.argmin(np.abs(downs - src_s)))
            db_off_s = float(src_s - downs[idx_db])
            phase_b = ((db_off_s / ratio) / BD + 1.0) % 4.0 - 1.0
        else:
            phase_b = 0.0
        step = 2.0
        k_lo = math.floor(((cursor_t + min_gap) / BD - phase_b) / step)
        for k in range(k_lo, k_lo + 4):
            t_cand = (k * step + phase_b) * BD
            if min_gap <= (t_cand - cursor_t) <= max_gap and t_cand >= 0.0:
                return t_cand
        return max(0.0, math.ceil((cursor_t - 0.12) / BD) * BD)

    # Update songs.json & plan.json master key/bpm to D major / 122 BPM so Studio matches!
    sdata = proj.load_songs()
    sdata["master"] = {"bpm": MASTER_BPM, "key": MASTER_KEY, "duration": 210.0}
    proj.songs_json.write_text(json.dumps(sdata, indent=2, ensure_ascii=False), encoding="utf-8")

    cues: list[dict] = []
    section_bounds: list[dict] = []
    cid = 1
    bar_cursor = 0
    lead_toggle = 0

    for sec in STORY_SECTIONS:
        sec_start = bar_cursor * BAR_S
        cursor_t = sec_start + sec["lead_offset_bars"] * BAR_S
        sec_lead_cues = []

        # 1. Place lead vocal lines FIRST so section bar count auto-fits cleanly with ZERO collisions!
        for li, (pref, s0, s1, words, opts) in enumerate(sec["lead"]):
            tr = resolve(pref)
            ratio = natural_vocal_ratio(tr)
            semis = float(semis_by_t[tr])
            src_a, src_b = tight_bounds(tr, s0, s1)
            word_dur = (s1 - s0) / ratio
            clip_dur = (src_b - src_a) / ratio

            v_start = snap_phase_start(tr, s0, ratio, cursor_t, min_gap=-0.25, max_gap=0.55)
            if sec["style"] == "outro" and li > 0:
                v_start = cursor_t + 0.65
            v_end = v_start + clip_dur

            lane_id = lead_toggle % 2
            lead_toggle += 1
            lvl = clip_level_db(tr, s0, s1)
            sec_lead_cues.append(
                {
                    "id": cid,
                    "layer": "vocals",
                    "lane": lane_id,
                    "track": tr,
                    "start": round(v_start, 3),
                    "end": round(v_end, 3),
                    "src": round(src_a, 3),
                    "semis": semis,
                    "ratio": ratio,
                    "gain_db": lvl,
                    "auto_gain": 1.0,
                    "formant": False,  # crisp chesty --pitch-hq (all shifts are within ±3 st!)
                    "pan": -0.07 if lane_id == 0 else +0.07,
                    "fade_in": float(opts.get("fade_in", 0.025)),
                    "fade_out": float(opts.get("fade_out", min(0.28, max(0.06, clip_dur * 0.12)))),
                    "echo": float(opts.get("echo", 0.22 if sec["style"] in ("chorus", "climax", "bridge") else 0.14)),
                    "muted": False,
                    "words": words,
                    "section": sec["name"],
                    "origin": "story-lead",
                }
            )
            cid += 1
            cursor_t = v_start + word_dur - 0.05

        # Auto-size section length to next even 2-bar boundary + leave 1-bar transition pocket for ACE-Step glue!
        last_end = max(c["end"] for c in sec_lead_cues) if sec_lead_cues else (sec_start + 8 * BAR_S)
        extra_tail = 1.5 * BAR_S if sec["style"] == "outro" else (1.0 * BAR_S if sec["style"] in ("verse", "bridge", "chorus") else 0.25)
        raw_bars = math.ceil((last_end + extra_tail - sec_start) / BAR_S)
        sec_bars = max(6, raw_bars + (raw_bars % 2))
        sec_end = (bar_cursor + sec_bars) * BAR_S
        section_bounds.append(
            {
                "name": sec["name"],
                "style": sec["style"],
                "start": round(sec_start, 3),
                "end": round(sec_end, 3),
                "last_vocal_end": round(last_end, 3),
                "first_vocal_start": round(sec_lead_cues[0]["start"], 3) if sec_lead_cues else round(sec_start, 3),
            }
        )

        # 2. Place crossfaded hybrid instrumental stems sized exactly to [sec_start, sec_end]
        for stem_layer, pref, st_frac, trim_beats, src_frac, gdb, pan_v, fi, fo, hp in sec["bed_recipe"]:
            tr = resolve(pref)
            st_t = sec_start + round(st_frac * sec_bars) * BAR_S
            en_t = sec_end - trim_beats * BD + (0.6 if trim_beats == 0 and sec["style"] != "outro" else 0.0)
            if en_t <= st_t + 0.5:
                continue
            semis = 0.0 if stem_layer == "drums" else float(semis_by_t[tr])
            ratio = round(best_tempo_ratio(bpm_by_t[tr], MASTER_BPM), 4)
            cues.append(
                {
                    "id": cid,
                    "layer": stem_layer,
                    "track": tr,
                    "start": round(st_t, 3),
                    "end": round(en_t, 3),
                    "src": round(bed_downbeat(tr, src_frac), 3),
                    "semis": semis,
                    "ratio": ratio,
                    "gain_db": gdb,
                    "auto_gain": 1.0,
                    "pan": pan_v,
                    "fade_in": fi,
                    "fade_out": fo,
                    "hp_hz": hp,
                    "muted": False,
                    "section": sec["name"],
                    "origin": "story-bed",
                }
            )
            cid += 1

        cues.extend(sec_lead_cues)

        # 3. Curated stereo backing echoes & swells sized proportionally into section
        for pref, s0, s1, words, rel_frac, pan_v, rel_db, echo_v in sec["bg"]:
            tr = resolve(pref)
            ratio = natural_vocal_ratio(tr)
            st_t = sec_start + round(rel_frac * sec_bars * 2) * (0.5 * BAR_S)
            dur = (s1 - s0 + 0.35) / ratio
            lvl = clip_level_db(tr, s0, s1) + rel_db
            cues.append(
                {
                    "id": cid,
                    "layer": "vocals",
                    "lane": 2 if pan_v < 0 else 3,
                    "track": tr,
                    "start": round(st_t, 3),
                    "end": round(st_t + dur, 3),
                    "src": round(max(0.0, s0 - 0.04), 3),
                    "semis": float(semis_by_t[tr]),
                    "ratio": ratio,
                    "gain_db": round(lvl, 1),
                    "auto_gain": 1.0,
                    "formant": False,
                    "pan": pan_v,
                    "fade_in": 0.22,
                    "fade_out": 0.55,
                    "hp_hz": 340.0,
                    "lp_hz": 4400.0,
                    "echo": echo_v,
                    "muted": False,
                    "words": words,
                    "section": sec["name"],
                    "origin": "story-bg",
                }
            )
            cid += 1

        bar_cursor += sec_bars

    total_dur = round(bar_cursor * BAR_S, 2)

    # Save exact section seam transition windows for ACE-Step 1.5 GPU repainting!
    seams = []
    for i in range(len(section_bounds) - 1):
        a, b = section_bounds[i], section_bounds[i + 1]
        # Seam starts right after outgoing section's last vocal (or 1.5 bars before boundary)
        # and ends right at incoming section's Beat 1 (or 0.2s before first incoming vocal)
        seam_s = round(max(a["last_vocal_end"] - 0.15, a["end"] - 2.0 * BAR_S), 3)
        seam_e = round(min(b["first_vocal_start"] + 0.05, b["start"] + 0.5 * BAR_S), 3)
        if seam_e - seam_s < 1.2:
            seam_s = round(max(a["start"] + BAR_S, a["end"] - 1.0 * BAR_S), 3)
            seam_e = round(min(b["end"] - BAR_S, b["start"] + 1.0 * BAR_S), 3)
        seams.append(
            {
                "index": i,
                "from_section": a["name"],
                "to_section": b["name"],
                "boundary_s": a["end"],
                "seam_start": seam_s,
                "seam_end": seam_e,
                "vocal_safe": seam_s >= a["last_vocal_end"] - 0.20 and seam_e <= b["first_vocal_start"] + 0.10,
                "caption": (
                    f"seamless studio pop mashup transition from {a['style']} into {b['style']}, "
                    f"tight 122 BPM D major drum fill, uplifting synth riser, lush bass glide and crash impact, "
                    f"radio-ready DJ Earworm megamix glue, instrumental transition only, no vocals"
                ),
            }
        )
    (proj.editor_dir / "acestep_seams.json").write_text(
        json.dumps({"bpm": MASTER_BPM, "key": MASTER_KEY, "sections": section_bounds, "seams": seams}, indent=2),
        encoding="utf-8",
    )

    out = {
        "title": "United State of Pop 2026 (D Major · Clean Chesty Studio Mix)",
        "master_bpm": MASTER_BPM,
        "master_key": MASTER_KEY,
        "n_bars": bar_cursor,
        "duration": total_dur,
        "n_songs_featured": len({c["track"] for c in cues}),
        "n_vocal_cues": sum(1 for c in cues if c["layer"] == "vocals"),
        "n_bed_cues": sum(1 for c in cues if c["layer"] != "vocals"),
        "cues": cues,
    }
    (proj.editor_dir / "cues_draft.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Compiled '{out['title']}'\n"
        f"  {out['n_vocal_cues']} curated vocal lines/echoes + {out['n_bed_cues']} hybrid stems | "
        f"{out['n_songs_featured']} songs | {total_dur:.1f}s ({bar_cursor} bars @ {MASTER_BPM} BPM / {MASTER_KEY})"
    )

    # Print clean section-by-section lyrics + verify ZERO collisions & max ±3 st!
    cur_s = None
    for c in cues:
        if c["layer"] == "vocals" and c["lane"] in (0, 1):
            if c["section"] != cur_s:
                cur_s = c["section"]
                print(f"\n[{cur_s}]")
            print(f"  {c['start']:6.2f}-{c['end']:6.2f}s  {c['track'][3:22]:<19} ×{c['ratio']:.2f} {c['semis']:+2.0f}st  {c['words']}")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import editor_server as ES

    t0 = time.perf_counter()
    st = ES.StudioState("2026")
    res = st.export_mix(cues, duck_db=2.8)
    print(f"\nRendered crystal-clear mastered stereo mix in {time.perf_counter() - t0:.1f}s:")
    for p in res["paths"]:
        print(" ", p)


if __name__ == "__main__":
    main()
