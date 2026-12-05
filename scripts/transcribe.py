"""Transcribe vocal stems with ElevenLabs Scribe (word timestamps + diarization).

Fixes:
- Multi-project support (--project 2009 | 2026).
- Prefers cleaner BS-RoFormer vocal stems when available (instead of always HTDemucs).
- Removes hardcoded external sibling path; reads $ELEVENLABS_API_KEY, project .env,
  or optional --key-file.

Usage:
  ELEVENLABS_API_KEY=... .venv/bin/python scripts/transcribe.py --project 2026
  .venv/bin/python scripts/transcribe.py --project 2009 --only 00 --force
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project
from mashlab.project import ROOT

API = "https://api.elevenlabs.io/v1/speech-to-text"


def resolve_api_key(key_file: str | None = None) -> str:
    if os.environ.get("ELEVENLABS_API_KEY"):
        return os.environ["ELEVENLABS_API_KEY"].strip()
    candidates = [Path(key_file)] if key_file else [ROOT / ".elevenlabs_key", ROOT / ".env"]
    for p in candidates:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8").strip()
        if p.name == ".env":
            for line in txt.splitlines():
                if line.startswith("ELEVENLABS_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
        elif txt:
            return txt
    sys.exit("No ElevenLabs API key found. Set ELEVENLABS_API_KEY or pass --key-file <path>.")


def multipart(fields: dict[str, str], path: Path) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    parts.append(
        f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        f"Content-Type: audio/mpeg\r\n\r\n".encode()
    )
    parts.append(path.read_bytes())
    parts.append(f"\r\n--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def transcribe_track(proj: Project, track: str, key: str, force: bool = False) -> str:
    out = proj.lyrics_dir / f"{track}.json"
    if out.exists() and not force:
        return f"skip  {track}"
    voc_wav = proj.vocal_stem_path(track, prefer="best")
    if not voc_wav.exists():
        return f"MISS  {track}: no vocal stem found"
    mp3_dir = proj.lyrics_dir / "audio"
    mp3_dir.mkdir(parents=True, exist_ok=True)
    mp3 = mp3_dir / f"{track}.mp3"
    if force or not mp3.exists():
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", str(voc_wav), "-ac", "1", "-b:a", "128k", str(mp3)],
            check=True,
        )
    fields = {
        "model_id": "scribe_v2",
        "language_code": "en",
        "timestamps_granularity": "word",
        "tag_audio_events": "false",
        "diarize": "true",
    }
    body, ctype = multipart(fields, mp3)
    req = urllib.request.Request(API, data=body, method="POST", headers={"xi-api-key": key, "Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            res = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return f"FAIL  {track}: HTTP {e.code} {e.read().decode(errors='replace')[:300]}"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    words = [w for w in res.get("words", []) if w.get("type", "word") == "word"]
    speakers = len({w.get("speaker_id") for w in words})
    return f"done  {track} ({voc_wav.parent.parent.name}): {len(words)} words, {speakers} speakers"


def main() -> None:
    ap = argparse.ArgumentParser(description="Transcribe vocal stems with ElevenLabs Scribe.")
    ap.add_argument("--project", default="2009")
    ap.add_argument("--only", nargs="*", default=None, help="Only transcribe track IDs (e.g. 00 01)")
    ap.add_argument("--force", action="store_true", help="Re-transcribe existing JSONs")
    ap.add_argument("--key-file", default=None, help="Optional path to file containing API key")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    proj = Project.load(args.project)
    proj.ensure_dirs()
    key = resolve_api_key(args.key_file)

    tracks = []
    if proj.mashup_track():
        tracks.append(proj.mashup_track())
    tracks.extend(proj.source_tracks())
    if args.only:
        only = set(args.only)
        tracks = [t for t in tracks if t.split("_", 1)[0] in only]

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for msg in ex.map(lambda t: transcribe_track(proj, t, key, force=args.force), tracks):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
