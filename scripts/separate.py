"""Unified stem separation CLI (HTDemucs 4-stem + batched BS-RoFormer 2-stem) on Apple Silicon MPS.

Replaces both separate.py and separate_roformer.py:
- Multi-project support (--project 2009 | 2026).
- Uses batched MDXC inference (--batch-size 4) for BS-RoFormer so separation is much faster.
- Atomic directory writes and cleanup of _tmp on completion or Ctrl-C.

Usage:
  .venv/bin/python scripts/separate.py --project 2026 --model htdemucs
  .venv/bin/python scripts/separate.py --project 2026 --model roformer --batch-size 4
  .venv/bin/python scripts/separate.py --project 2026 --model both
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project

ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


def run_htdemucs(proj: Project, files: list[Path], device: str) -> None:
    out_root = proj.stems_dir
    todo = [f for f in files if not (out_root / "htdemucs" / f.stem / "vocals.wav").exists()]
    print(f"[htdemucs] {len(todo)} of {len(files)} tracks to separate", flush=True)
    if not todo:
        return
    subprocess.run(
        [sys.executable, "-m", "demucs", "-n", "htdemucs", "-d", device, "-o", str(out_root), *map(str, todo)],
        check=True,
    )


def run_roformer(proj: Project, files: list[Path], batch_size: int, overlap: int) -> None:
    from audio_separator.separator import Separator

    out_dir = proj.stems_dir / "roformer"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [f for f in files if not (out_dir / f.stem / "vocals.wav").exists()]
    print(f"[roformer] {len(todo)} of {len(files)} tracks to separate (batch_size={batch_size}, overlap={overlap})", flush=True)
    if not todo:
        return

    tmp = out_dir / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        sep = Separator(
            output_dir=str(tmp),
            output_format="WAV",
            model_file_dir=str(proj.tools_dir / "models"),
            mdxc_params={"batch_size": batch_size, "overlap": overlap},
        )
        sep.load_model(model_filename=ROFORMER_MODEL)
        for n, f in enumerate(todo, 1):
            outs = sep.separate(str(f))
            dst = out_dir / f.stem
            dst_tmp = out_dir / f".{f.stem}.tmp"
            if dst_tmp.exists():
                shutil.rmtree(dst_tmp)
            dst_tmp.mkdir(parents=True, exist_ok=True)
            for o in outs:
                p = Path(o) if Path(o).is_absolute() else tmp / o
                name = "vocals.wav" if "(Vocals)" in p.name else "instrumental.wav"
                shutil.move(str(p), dst_tmp / name)
            if dst.exists():
                shutil.rmtree(dst)
            dst_tmp.rename(dst)
            print(f"  [{n}/{len(todo)}] {f.stem}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Separate tracks into stems with HTDemucs and/or BS-RoFormer.")
    ap.add_argument("--project", default="2009")
    ap.add_argument("--model", default="htdemucs", choices=["htdemucs", "roformer", "both"])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch-size", type=int, default=4, help="BS-RoFormer chunk batch size (default: 4)")
    ap.add_argument("--overlap", type=int, default=2, help="BS-RoFormer overlap (2 is 2x faster than 4 with near-identical SDR)")
    ap.add_argument("--only", nargs="*", default=None, help="Only separate tracks matching these ID prefixes")
    args = ap.parse_args()

    proj = Project.load(args.project)
    proj.ensure_dirs()
    files = proj.all_audio_files()
    if args.only:
        only = set(args.only)
        files = [f for f in files if f.stem.split("_", 1)[0] in only]

    if args.model in ("htdemucs", "both"):
        run_htdemucs(proj, files, args.device)
    if args.model in ("roformer", "both"):
        run_roformer(proj, files, args.batch_size, args.overlap)


if __name__ == "__main__":
    main()
