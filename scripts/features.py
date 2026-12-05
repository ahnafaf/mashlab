"""Tempo, musical key, and Camelot analysis for every track in a project -> analysis/features.csv.

Fixes:
- Multi-project support (--project 2009 | 2026).
- Uses Project.all_audio_files() instead of unsafe audio/*/*.wav glob (never picks up audio/_bad/).
- Uses fixed octave-invariant precise_bpm() + combined Temperley/KS energy-weighted key detection.

Usage:
  .venv/bin/python scripts/features.py --project 2026
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project
from mashlab.tempo import analyze_track_features


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze BPM, key, and Camelot for all tracks in a project.")
    ap.add_argument("--project", default="2009")
    args = ap.parse_args()

    proj = Project.load(args.project)
    proj.ensure_dirs()
    files = proj.all_audio_files()
    if not files:
        sys.exit(f"No audio files found in {proj.audio_dir}")

    tracks = [f.stem for f in files]
    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(lambda t: analyze_track_features(proj, t), tracks))

    for r in rows:
        print(f"{r['track']:<48} {r['bpm']:>7.2f} BPM  {r['key']:<10} {r['camelot']:<4} (conf {r['key_conf']:.2f})")

    out_csv = proj.analysis_dir / "features.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    main()
