"""Run the unified mashup decoder (beds + word/audio-stitched vocals + mastered rebuild).

Usage:
  .venv/bin/python scripts/decode_mashup.py [--project 2009] [--max-time 30] [--stems consistent|htdemucs|roformer]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project
from mashlab.decoder import decode_full_mashup


def main() -> None:
    ap = argparse.ArgumentParser(description="Decode a mashup into beds + stitched vocal cues.")
    ap.add_argument("--project", default="2009", help="Project name (default: 2009)")
    ap.add_argument("--max-time", type=float, default=None, help="Decode only first N seconds (default: full track)")
    ap.add_argument("--stems", default="consistent", choices=["consistent", "htdemucs", "roformer", "best"])
    ap.add_argument("--render-stems", default="best", choices=["consistent", "htdemucs", "roformer", "best"])
    ap.add_argument("--no-formant", action="store_true", help="Disable Rubber Band formant preservation")
    args = ap.parse_args()

    t0 = time.perf_counter()
    proj = Project.load(args.project)
    summary = decode_full_mashup(
        proj,
        max_time=args.max_time,
        prefer_stems=args.stems,
        render_stems=args.render_stems,
        formant=not args.no_formant,
    )
    dt = time.perf_counter() - t0
    print(f"\nCompleted in {dt:.1f}s:")
    for k, v in summary.items():
        print(f"  {k:<22}: {v}")
    print(f"  outputs               : {proj.decode_dir}")


if __name__ == "__main__":
    main()
