"""Fetch studio audio for a mashup project (local study / remix copies).

Improvements over legacy fetch.py:
- Multi-project support (--project 2009 | 2026).
- Filters out Official Videos, Music Videos, and Lyric uploads (prevents non-album
  intros/outros/SFX from polluting stems and beat grids).
- Prefers YouTube auto-generated "Topic" / "Provided to YouTube" studio masters.
- Atomic fetch_log.json updates and clean error handling.

Usage:
  .venv/bin/python scripts/fetch.py --project 2026 [--limit 25] [--workers 3]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yt_dlp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project
from mashlab.project import slugify

BAD = re.compile(
    r"\b("
    r"live|remix|cover|slowed|sped|reverb|karaoke|instrumental|acoustic|"
    r"lyrics?|lyric video|official video|music video|official music video|"
    r"8d|nightcore|reaction|mashup|clean version|edited|parody|tribute|piano|"
    r"colors show|tiny desk|vevo dscvr|glowin|unplugged|session"
    r")\b",
    re.I,
)


def score_candidate(entry: dict, target_dur: float | None, allow_mashup: bool, song_title: str) -> float | None:
    title = entry.get("title") or ""
    dur = entry.get("duration") or 0
    channel = (entry.get("channel") or entry.get("uploader") or "").lower()
    if not dur or dur < 60 or dur > 600:
        return None
    # Verify the candidate actually matches the requested song title (prevents wrong-song downloads)
    if song_title:
        title_words = [w for w in re.findall(r"[a-z0-9]+", song_title.lower()) if len(w) >= 2]
        cand_low = re.sub(r"[^a-z0-9]+", " ", title.lower())
        if title_words and sum(1 for w in title_words if w in cand_low) < max(1, (len(title_words) + 1) // 2):
            return None
    clean = re.sub(re.escape(song_title), "", title, flags=re.I) if song_title else title
    if not allow_mashup and BAD.search(clean):
        return None
    # Duration diff penalty (seconds)
    score = abs(dur - target_dur) if target_dur else 0.0
    # Strongly prefer auto-generated studio "Topic" tracks & "Official Audio"
    if channel.endswith(" - topic") or "topic" in channel:
        score -= 15.0
    if "official audio" in title.lower():
        score -= 6.0
    if "visualizer" in title.lower():
        score += 3.0
    return score


def pick(query: str, duration: float | None, allow_mashup: bool = False, song_title: str = ""):
    with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(f"ytsearch10:{query}", download=False)
        entries = info.get("entries") or []
    best = None
    for e in entries:
        sc = score_candidate(e, duration, allow_mashup, song_title)
        if sc is None:
            continue
        if best is None or sc < best[0]:
            best = (sc, e)
    # Fallback: relax filter slightly if every result was filtered (keep duration check)
    if best is None and entries:
        for e in entries:
            dur = e.get("duration") or 0
            if 90 <= dur <= 480:
                diff = abs(dur - duration) if duration else 0.0
                if best is None or diff < best[0]:
                    best = (diff, e)
    return best


def download(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out.with_suffix(".%(ext)s")),
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        "postprocessor_args": ["-ar", "44100", "-ac", "2"],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch studio audio for a project.")
    ap.add_argument("--project", default="2009", help="Project name (default: 2009)")
    ap.add_argument("--limit", type=int, default=None, help="Only fetch first N source songs")
    ap.add_argument("--only", nargs="*", default=None, help="Only fetch specific song IDs (e.g. 01 05)")
    ap.add_argument("--workers", type=int, default=5, help="Parallel downloads (default: 5)")
    args = ap.parse_args()

    proj = Project.load(args.project)
    proj.ensure_dirs()
    songs = proj.load_songs()

    jobs = []
    if songs.get("mashup"):
        m = songs["mashup"]
        jobs.append((proj.mashup_dir, m, m.get("query") or f"{m['artist']} {m['title']}", True))

    sources = songs.get("sources", [])
    if args.limit:
        sources = sources[: args.limit]
    for s in sources:
        q = s.get("query") or f"{s['artist']} {s['title']} official audio"
        jobs.append((proj.sources_dir, s, q, False))

    only = set(args.only) if args.only else None
    log_path = proj.audio_dir / "fetch_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    log_lock = threading.Lock()

    def run_one(job):
        folder, s, q, is_mash = job
        sid = str(s["id"])
        if only and sid not in only:
            return
        out = folder / f"{sid}_{slugify(s['title'])}.wav"
        if out.exists():
            print(f"skip  {out.name}", flush=True)
            return
        try:
            best = pick(q, s.get("duration"), is_mash, s["title"])
            if not best:
                print(f"FAIL  {s['title']}: no candidate", flush=True)
                return
            _, e = best
            diff = abs((e.get("duration") or 0) - s["duration"]) if s.get("duration") else 0
            flag = f"  <-- check, length off by {diff:.0f}s" if diff > 10 else ""
            chan = e.get("channel") or e.get("uploader") or ""
            print(f"get   {out.name} <- '{e['title']}' [{chan}] ({e.get('duration')}s){flag}", flush=True)
            download(e["url"], out)
            with log_lock:
                log[sid] = {
                    "title": e["title"],
                    "channel": chan,
                    "url": e["url"],
                    "duration": e.get("duration"),
                    "diff": diff,
                }
                log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"ERROR {s['title']}: {exc}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        list(ex.map(run_one, jobs))


if __name__ == "__main__":
    main()
