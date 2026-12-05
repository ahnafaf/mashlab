"""2026 Year-End Mashup Planner CLI.

Usage:
  # 1. Initialize projects/2026/songs.json from songs_2026.json (top 25 non-holiday hits):
  .venv/bin/python scripts/plan_2026.py init --top 25

  # 2. Fetch audio, separate stems, track beats, analyze features, transcribe vocals:
  .venv/bin/python scripts/fetch.py --project 2026
  .venv/bin/python scripts/separate.py --project 2026 --model htdemucs
  .venv/bin/python scripts/beats.py --project 2026
  .venv/bin/python scripts/features.py --project 2026
  .venv/bin/python scripts/transcribe.py --project 2026

  # 3. Optimize Master Key & Master BPM, rank backbone beds, discover shared lyric themes,
  #    and generate a starter arrangement for the Web Mashup Studio:
  .venv/bin/python scripts/plan_2026.py analyze --project 2026
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project
from mashlab.arranger import build_phase_locked_arrangement, extract_vocal_phrases
from mashlab.planner import analyze_and_plan, init_2026_project


def main() -> None:
    ap = argparse.ArgumentParser(description="Initialize and optimize a 2026 (or 2009) mashup project.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Create projects/2026/songs.json from songs_2026.json")
    p_init.add_argument("--top", type=int, default=25, help="Number of top 2026 hits to include (default: 25)")
    p_init.add_argument("--include-holiday", action="store_true", help="Include holiday catalog tracks")
    p_init.add_argument("--project", default="2026", help="Project name (default: 2026)")

    p_ana = sub.add_parser("analyze", help="Optimize Master Key/BPM, rank backbone beds, find lyric themes")
    p_ana.add_argument("--project", default="2026", help="Project name (2026 or 2009)")
    p_ana.add_argument("--bpm", type=float, default=None, help="Override Master BPM")
    p_ana.add_argument("--key", type=str, default=None, help="Override Master Key (e.g. 'D major')")

    args = ap.parse_args()

    if args.cmd == "init":
        proj = init_2026_project(top_n=args.top, exclude_holiday=not args.include_holiday, project_name=args.project)
        songs = proj.load_songs()["sources"]
        print(f"Initialized project '{proj.name}' -> {proj.songs_json} ({len(songs)} songs):")
        for s in songs:
            print(f"  {s['id']}  #{s['rank_2026']:<2}  {s['title']} — {s['artist']}")
        print(f"\nNext steps:")
        print(f"  .venv/bin/python scripts/fetch.py --project {proj.name}")
        print(f"  .venv/bin/python scripts/separate.py --project {proj.name} --model htdemucs")
        print(f"  .venv/bin/python scripts/beats.py --project {proj.name}")
        print(f"  .venv/bin/python scripts/features.py --project {proj.name}")
        print(f"  .venv/bin/python scripts/plan_2026.py analyze --project {proj.name}")
        return

    if args.cmd == "analyze":
        proj = Project.load(args.project)
        plan = analyze_and_plan(proj, target_bpm=args.bpm, target_key=args.key)
        print(f"=== Mashup Plan: {proj.name} ===")
        print(f"Optimal Master Key : {plan['master_key']} (mean |shift| = {plan['optimization']['top_keys'][0]['mean_abs_semis']} st)")
        print(f"Optimal Master BPM : {plan['master_bpm']} BPM (mean stretch = {plan['optimization']['top_bpms'][0]['mean_pct_change']}%)")
        print("\nTop 5 Backbone Bed Candidates:")
        for c in plan["top_backbones"][:5]:
            print(f"  [{c['bed_score']:5.1f}] {c['track']:<42} {c['bpm']:>6.1f} BPM  {c['key']:<10} -> {c['rec_semis']:+d}st ×{c['rec_ratio']:.3f}")
        if plan["shared_lyric_themes"]:
            print("\nTop 10 Shared Thematic Lyric Hooks:")
            for th in plan["shared_lyric_themes"][:10]:
                print(f"  '{th['phrase']}' ({th['kind']}) in {th['n_songs']} songs")
        # If vocal lyrics exist and this is a creation project, also build the phase-locked vocal arrangement!
        if not proj.mashup_track() and any((proj.lyrics_dir / f"{t}.json").exists() for t in proj.source_tracks()):
            print("\nExtracting beat-phase-locked vocal phrases & building 8-section arrangement...", flush=True)
            phrases = extract_vocal_phrases(proj)
            arr = build_phase_locked_arrangement(proj, plan, phrases=phrases)
            print(
                f"Arrangement ready -> {proj.editor_dir / 'cues_draft.json'}\n"
                f"  {len(phrases)} clean vocal phrases extracted | "
                f"{arr['n_vocal_cues']} phase-locked vocals + {arr['n_bed_cues']} beds | "
                f"{arr['n_songs_featured']} songs featured | {arr['duration']:.1f}s ({arr['n_bars']} bars)"
            )
        print(f"\nSaved blueprint -> {proj.analysis_dir / 'plan_report.md'}")


if __name__ == "__main__":
    main()
