"""Beat + downbeat tracking with Beat This! (ISMIR 2024) on full mixes.

Uses mashlab.tempo.precise_bpm_from_beats() for accurate octave-invariant BPM reporting.

Usage:
  .venv/bin/python scripts/beats.py --project 2026 [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project
from mashlab.tempo import precise_bpm_from_beats


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Beat This! beat + downbeat tracker on a project.")
    ap.add_argument("--project", default="2009")
    ap.add_argument("--force", action="store_true", help="Recompute even if JSON already exists")
    args = ap.parse_args()

    proj = Project.load(args.project)
    proj.ensure_dirs()
    files = proj.all_audio_files()
    if not files:
        sys.exit(f"No audio files found in {proj.audio_dir}")

    todo = [f for f in files if args.force or not (proj.beats_dir / f"{f.stem}.json").exists()]
    if todo:
        from beat_this.inference import File2Beats

        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        f2b = File2Beats(checkpoint_path="final0", device=dev, dbn=False)
        for f in todo:
            beats, downs = f2b(str(f))
            ibi = np.diff(beats)
            valid = ibi[(ibi > 0.2) & (ibi < 2.0)]
            pb = precise_bpm_from_beats(beats)
            rec = {
                "track": f.stem,
                "bpm": round(pb, 3),
                "bpm_median": round(float(60.0 / np.median(valid)), 2) if len(valid) else 120.0,
                "bpm_std": round(float(np.std(60.0 / valid)), 2) if len(valid) else 0.0,
                "n_beats": int(len(beats)),
                "n_bars": int(len(downs)),
                "beats_per_bar": round(float(np.median(np.diff(np.searchsorted(beats, downs)))), 1) if len(downs) > 2 else None,
            }
            payload = {
                "beats": np.round(beats, 4).tolist(),
                "downbeats": np.round(downs, 4).tolist(),
                **rec,
            }
            (proj.beats_dir / f"{f.stem}.json").write_text(json.dumps(payload), encoding="utf-8")
            print(f"{f.stem:<48} {rec['bpm']:>7.2f} BPM  ±{rec['bpm_std']:<5} {rec['beats_per_bar']}/bar", flush=True)

    # Rebuild summary.csv from all beat JSONs (using fixed precise_bpm)
    rows = []
    for f in files:
        p = proj.beats_dir / f"{f.stem}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        b = np.asarray(d["beats"], dtype=np.float64)
        rows.append(
            {
                "track": f.stem,
                "bpm": round(precise_bpm_from_beats(b), 3),
                "bpm_std": d.get("bpm_std"),
                "n_beats": d.get("n_beats", len(b)),
                "n_bars": d.get("n_bars", len(d.get("downbeats", []))),
                "beats_per_bar": d.get("beats_per_bar"),
            }
        )
    pd.DataFrame(rows).to_csv(proj.beats_dir / "summary.csv", index=False)
    print(f"Wrote {proj.beats_dir / 'summary.csv'} ({len(rows)} tracks)")


if __name__ == "__main__":
    main()
