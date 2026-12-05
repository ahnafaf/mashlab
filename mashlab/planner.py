"""2026 Mashup Planner: Pool builder, global Master Key & Master BPM optimizer,
backbone bed recommender, thematic lyric hook finder, and starter arrangement generator.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .lyrics import LyricIndex
from .project import ROOT, Project
from .tempo import (
    NOTES,
    analyze_track_features,
    best_semitone_shift,
    best_tempo_ratio,
    camelot_code,
    load_beats,
    parse_key,
    relative_major_tonic,
)


def init_2026_project(
    top_n: int = 25,
    exclude_holiday: bool = True,
    source_json: Path | None = None,
    project_name: str = "2026",
) -> Project:
    """Initialize projects/2026/songs.json from songs_2026.json."""
    src_path = source_json or (ROOT / "songs_2026.json")
    raw = json.loads(src_path.read_text(encoding="utf-8"))
    pool = []
    for entry in raw.get("songs", []):
        ev = entry.get("evidence", "")
        if exclude_holiday and "HOLIDAY" in ev.upper():
            continue
        pool.append(entry)
        if len(pool) >= top_n:
            break

    sources = []
    for i, s in enumerate(pool, 1):
        sources.append(
            {
                "id": f"{i:02d}",
                "title": s["title"],
                "artist": s["artist"],
                "duration": None,
                "rank_2026": s.get("rank"),
                "peak": s.get("peak"),
                "weeks_at_1": s.get("weeks_at_1"),
                "release_year": s.get("release_year"),
            }
        )

    proj = Project.load(project_name)
    proj.ensure_dirs()
    payload = {
        "mashup": None,
        "master": {"bpm": 128.0, "key": "C major", "duration": 270.0},
        "sources": sources,
    }
    proj.songs_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return proj


def optimize_master_key_bpm(df: pd.DataFrame, bpm_range: tuple[float, float] = (116.0, 136.0)) -> dict:
    """Find the optimal Master Key and Master BPM that minimize pitch-shift and time-stretch
    distortion across the entire source song pool.
    """
    if df.empty:
        return {"master_key": "C major", "master_bpm": 128.0, "top_keys": [], "top_bpms": []}

    # --- 1. Optimal diatonic key family (all 12 major keys + relative minor) ---
    key_scores = []
    for tgt_tonic in range(12):
        shifts = []
        penalties = []
        within_2 = 0
        within_3 = 0
        for r in df.itertuples():
            st, sm = parse_key(r.key)
            d = abs(best_semitone_shift(st, sm, tgt_tonic, "major"))
            shifts.append(d)
            # Non-linear vocal distortion cost: <=2st cheap, 3st moderate, >=4st steep
            pen = d if d <= 2 else (d * 1.4 if d == 3 else d * 2.3)
            penalties.append(pen)
            if d <= 2:
                within_2 += 1
            if d <= 3:
                within_3 += 1
        rel_minor = (tgt_tonic + 9) % 12
        key_scores.append(
            {
                "key": f"{NOTES[tgt_tonic]} major",
                "relative_minor": f"{NOTES[rel_minor]} minor",
                "camelot": f"{camelot_code(tgt_tonic, 'major')} / {camelot_code(rel_minor, 'minor')}",
                "mean_abs_semis": round(float(np.mean(shifts)), 2),
                "max_abs_semis": int(max(shifts)),
                "within_2st": f"{within_2}/{len(df)}",
                "within_3st": f"{within_3}/{len(df)}",
                "cost": round(float(np.mean(penalties)), 3),
            }
        )
    key_scores.sort(key=lambda x: x["cost"])

    # --- 2. Optimal Master BPM (grid search 116..136 in 0.5 BPM steps) ---
    bpm_scores = []
    bpms = df["bpm"].astype(float).tolist()
    for cand in np.arange(bpm_range[0], bpm_range[1] + 0.01, 0.5):
        ratios = [best_tempo_ratio(b, float(cand)) for b in bpms]
        log_errs = [abs(math.log2(r)) for r in ratios]
        within_15pct = sum(1 for r in ratios if 0.85 <= r <= 1.18)
        # Prefer slight speedup over heavy slowdown (pop energy rule of thumb)
        cost = float(np.mean([e * (1.2 if r < 0.85 else 1.0) for e, r in zip(log_errs, ratios)]))
        bpm_scores.append(
            {
                "bpm": round(float(cand), 1),
                "mean_pct_change": round(float(np.mean([abs(r - 1.0) * 100 for r in ratios])), 1),
                "within_15pct": f"{within_15pct}/{len(df)}",
                "cost": round(cost, 4),
            }
        )
    bpm_scores.sort(key=lambda x: x["cost"])

    return {
        "master_key": key_scores[0]["key"],
        "master_bpm": bpm_scores[0]["bpm"],
        "top_keys": key_scores[:5],
        "top_bpms": bpm_scores[:5],
    }


def build_compatibility_table(
    project: Project,
    df: pd.DataFrame,
    master_bpm: float,
    master_key: str,
) -> list[dict]:
    """Per-song compatibility, recommended shift, stretch ratio, and backbone bed score."""
    tgt_tonic, tgt_mode = parse_key(master_key)
    meta = project.track_id_map()
    rows = []
    for r in df.itertuples():
        st, sm = parse_key(r.key)
        semis = best_semitone_shift(st, sm, tgt_tonic, tgt_mode)
        ratio = best_tempo_ratio(float(r.bpm), master_bpm)
        # Check tempo stability from Beat This! JSON if present
        bpm_std = None
        bpath = project.beats_dir / f"{r.track}.json"
        if bpath.exists():
            bdata = json.loads(bpath.read_text(encoding="utf-8"))
            bpm_std = bdata.get("bpm_std")

        # Backbone bed suitability (0..100): minimal pitch shift, minimal stretch, steady tempo, high key confidence
        pitch_score = max(0.0, 1.0 - abs(semis) / 6.0)
        tempo_score = max(0.0, 1.0 - abs(math.log2(ratio)) / 0.35)
        stab_score = 1.0 if bpm_std is None else max(0.0, 1.0 - float(bpm_std) / 20.0)
        key_conf = float(getattr(r, "key_conf", 0.7))
        bed_score = round(100.0 * (0.35 * pitch_score + 0.35 * tempo_score + 0.20 * stab_score + 0.10 * max(0.0, key_conf)), 1)

        m = meta.get(r.track, {})
        rows.append(
            {
                "track": r.track,
                "title": m.get("title", r.track),
                "artist": m.get("artist", ""),
                "bpm": round(float(r.bpm), 2),
                "key": r.key,
                "camelot": r.camelot,
                "key_conf": round(key_conf, 2),
                "rec_semis": int(semis),
                "rec_ratio": round(ratio, 4),
                "bpm_std": bpm_std,
                "bed_score": bed_score,
            }
        )
    return rows


def generate_starter_arrangement(
    project: Project,
    compat: list[dict],
    master_bpm: float,
) -> list[dict]:
    """Generate a starter 8-section Earworm-style arrangement scaffold using the top backbone beds."""
    beds_ranked = sorted(compat, key=lambda x: -x["bed_score"])
    if not beds_ranked:
        return []
    top_beds = beds_ranked[: min(4, len(beds_ranked))]
    bar_s = 4.0 * 60.0 / master_bpm

    # Classic 4-minute United State of Pop section arc (in bars)
    sections = [
        ("Intro", 8, top_beds[0]),
        ("Verse 1", 16, top_beds[min(1, len(top_beds) - 1)]),
        ("Chorus 1", 16, top_beds[0]),
        ("Verse 2", 16, top_beds[min(2, len(top_beds) - 1)]),
        ("Chorus 2", 16, top_beds[0]),
        ("Bridge / Breakdown", 8, top_beds[min(3, len(top_beds) - 1)]),
        ("Final Chorus", 16, top_beds[0]),
        ("Outro", 8, top_beds[min(1, len(top_beds) - 1)]),
    ]

    cues = []
    t = 0.0
    cid = 1
    for sec_name, n_bars, bed in sections:
        dur = n_bars * bar_s
        # Pick a clean downbeat inside the source around 30s (or chorus region)
        src_t = 30.0
        bpath = project.beats_dir / f"{bed['track']}.json"
        if bpath.exists():
            downs = load_beats(project, bed["track"]).get("downbeats", [])
            # Prefer a downbeat around 20-35% into the song (usually chorus/groove)
            if len(downs) > 16:
                src_t = float(downs[len(downs) // 4])
        cues.append(
            {
                "id": cid,
                "layer": "inst",
                "track": bed["track"],
                "start": round(t, 3),
                "end": round(t + dur, 3),
                "src": round(src_t, 3),
                "semis": float(bed["rec_semis"]),
                "ratio": float(bed["rec_ratio"]),
                "gain_db": 0.0,
                "auto_gain": 1.0,
                "muted": False,
                "section": sec_name,
                "origin": "planner-draft",
            }
        )
        t += dur
        cid += 1
    return cues


def analyze_and_plan(
    project: Project,
    target_bpm: float | None = None,
    target_key: str | None = None,
) -> dict:
    """Run full mashup compatibility optimization, bed ranking, lyric theme discovery,
    and write plan.json + plan_report.md (+ starter cues_draft.json for new mixes).
    """
    project.ensure_dirs()
    feat_csv = project.analysis_dir / "features.csv"
    source_tracks = project.source_tracks()
    if feat_csv.exists():
        df = pd.read_csv(feat_csv)
        # Normalize column name from legacy features.csv ('file' -> 'track')
        if "track" not in df.columns and "file" in df.columns:
            df["track"] = df["file"].str.replace(r"\.wav$", "", regex=True)
        # Keep only actual source tracks (exclude mashup 00_* and any stale _bad entries)
        if source_tracks:
            df = df[df["track"].isin(source_tracks)].reset_index(drop=True)
        else:
            df = df[~df["track"].str.startswith("00_")].reset_index(drop=True)
    else:
        if not source_tracks:
            raise RuntimeError(f"No audio tracks found in {project.audio_dir}. Run scripts/fetch.py --project {project.name} first.")
        df = pd.DataFrame([analyze_track_features(project, t) for t in source_tracks])
        df.to_csv(feat_csv, index=False)

    opt = optimize_master_key_bpm(df)
    master_bpm = float(target_bpm) if target_bpm is not None else float(opt["master_bpm"])
    master_key = target_key if target_key is not None else str(opt["master_key"])

    compat = build_compatibility_table(project, df, master_bpm, master_key)
    lidx = LyricIndex(project, source_tracks)
    themes = lidx.shared_themes(min_songs=3, top_k=35) if any(lidx.words_by_track.values()) else []

    plan = {
        "project": project.name,
        "master_bpm": master_bpm,
        "master_key": master_key,
        "optimization": opt,
        "compatibility": compat,
        "top_backbones": sorted(compat, key=lambda x: -x["bed_score"])[:8],
        "shared_lyric_themes": themes,
    }
    (project.analysis_dir / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    # Update songs.json master config if this is a creation project (no reference mashup)
    if project.songs_json.exists():
        sdata = project.load_songs()
        if not sdata.get("mashup"):
            sdata["master"] = {"bpm": master_bpm, "key": master_key, "duration": 270.0}
            project.songs_json.write_text(json.dumps(sdata, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generate starter draft arrangement for projects without a reference mashup
    if not project.mashup_track():
        draft = generate_starter_arrangement(project, compat, master_bpm)
        if draft:
            (project.editor_dir / "cues_draft.json").write_text(
                json.dumps({"master_bpm": master_bpm, "master_key": master_key, "cues": draft}, indent=2),
                encoding="utf-8",
            )

    # Write Markdown production blueprint
    md = _format_report_md(plan)
    (project.analysis_dir / "plan_report.md").write_text(md, encoding="utf-8")
    return plan


def _format_report_md(plan: dict) -> str:
    lines = [
        f"# Mashup Production Blueprint — Project `{plan['project']}`",
        "",
        f"- **Recommended Master Key:** `{plan['master_key']}`",
        f"- **Recommended Master BPM:** `{plan['master_bpm']}` BPM",
        "",
        "## Top 5 Master Key Candidates",
        "| Key | Relative Minor | Camelot | Mean |shift| | ≤2 st | ≤3 st |",
        "|---|---|---|---:|---:|---:|",
    ]
    for k in plan["optimization"]["top_keys"]:
        lines.append(
            f"| {k['key']} | {k['relative_minor']} | {k['camelot']} | {k['mean_abs_semis']} st | {k['within_2st']} | {k['within_3st']} |"
        )
    lines += [
        "",
        "## Top 5 Master BPM Candidates",
        "| BPM | Mean Stretch | Within ±15% |",
        "|---:|---:|---:|",
    ]
    for b in plan["optimization"]["top_bpms"]:
        lines.append(f"| {b['bpm']} | {b['mean_pct_change']}% | {b['within_15pct']} |")

    lines += [
        "",
        "## Top Backbone Instrumental Bed Candidates",
        "| Song | Artist | BPM | Key | Shift → Master | Ratio | Bed Score |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for c in plan["top_backbones"]:
        lines.append(
            f"| {c['title']} | {c['artist']} | {c['bpm']} | {c['key']} ({c['camelot']}) | {c['rec_semis']:+d} st | ×{c['rec_ratio']:.3f} | **{c['bed_score']}** |"
        )

    lines += [
        "",
        "## Full Song Pool Compatibility Table",
        "| Track | BPM | Key | Camelot | Shift | Ratio | Bed Score |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for c in plan["compatibility"]:
        lines.append(
            f"| {c['track']} | {c['bpm']} | {c['key']} | {c['camelot']} | {c['rec_semis']:+d} st | ×{c['rec_ratio']:.3f} | {c['bed_score']} |"
        )

    if plan["shared_lyric_themes"]:
        lines += [
            "",
            "## Shared Thematic Lyric Hooks (for Earworm-style Storytelling)",
            "| Phrase / Word | Kind | Songs | Example Tracks |",
            "|---|---|---:|---|",
        ]
        for th in plan["shared_lyric_themes"][:25]:
            ex = ", ".join(s.split("_", 1)[0] for s in th["songs"][:8])
            lines.append(f"| **{th['phrase']}** | {th['kind']} | {th['n_songs']} | {ex} |")

    return "\n".join(lines) + "\n"
