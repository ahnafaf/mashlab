"""Live Mission Control visualizer server for the Modal L40S GPU separation fleet.

Reads real-time state from projects/<project>/{audio/sources,audio/stems,analysis/beats}
and optionally tails the active Modal task log, serving viz/gpu_mission_control.html.

Usage:
  .venv/bin/python scripts/gpu_viz_server.py --project 2026 --port 8808 [--log /path/to/log]
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project
from mashlab.project import ROOT, slugify

PAGE = ROOT / "viz" / "gpu_mission_control.html"


def build_status(proj: Project, log_path: Path | None) -> dict:
    sdata = proj.load_songs()
    sources = sdata.get("sources", [])
    tracks = []
    done_count = 0
    for s in sources:
        sid = str(s["id"])
        slug = f"{sid}_{slugify(s['title'])}"
        has_src = (proj.sources_dir / f"{slug}.wav").exists()
        has_ro = (proj.stems_dir / "roformer" / slug / "vocals.wav").exists()
        has_dm = (proj.stems_dir / "htdemucs" / slug / "drums.wav").exists()
        bpath = proj.beats_dir / f"{slug}.json"
        has_beats = bpath.exists()
        bpm = None
        if has_beats:
            try:
                bpm = json.loads(bpath.read_text(encoding="utf-8")).get("bpm")
            except Exception:
                pass
        ready = has_ro and has_dm and has_beats
        if ready:
            done_count += 1
        tracks.append(
            {
                "id": sid,
                "slug": slug,
                "title": s["title"],
                "artist": s["artist"],
                "rank": s.get("rank_2026"),
                "has_src": has_src,
                "has_ro": has_ro,
                "has_dm": has_dm,
                "has_beats": has_beats,
                "ready": ready,
                "bpm": round(float(bpm), 1) if bpm else None,
            }
        )

    log_lines: list[str] = []
    phase = "READY"
    if log_path and log_path.exists():
        try:
            raw = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            log_lines = [ln for ln in raw[-60:] if ln.strip()][-28:]
            joined = "\n".join(raw[-80:])
            if "All " in joined and "tracks finished" in joined:
                phase = "COMPLETE"
            elif "dispatching to Modal" in joined or "[GPU " in joined or "received " in joined:
                phase = "SEPARATING"
            elif "Encoding lossless FLAC" in joined:
                phase = "ENCODING_FLAC"
            elif "Unpacking" in joined or "pip" in joined or "Collecting" in joined or "Building" in joined or "Creating image" in joined or "baked" in joined:
                phase = "BUILDING_IMAGE"
        except Exception:
            pass
    elif done_count == len(tracks) and tracks:
        phase = "COMPLETE"

    return {
        "project": proj.name,
        "phase": phase,
        "done": done_count,
        "total": len(tracks),
        "tracks": tracks,
        "log": log_lines,
    }


class Handler(BaseHTTPRequestHandler):
    proj: Project = None  # type: ignore
    log_path: Path | None = None

    def log_message(self, *args):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/status":
            body = json.dumps(build_status(self.proj, self.log_path)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live GPU cluster mission control visualization.")
    ap.add_argument("--project", default="2026")
    ap.add_argument("--port", type=int, default=8808)
    ap.add_argument("--log", default="", help="Optional path to live Modal task log")
    args = ap.parse_args()

    Handler.proj = Project.load(args.project)
    Handler.log_path = Path(args.log) if args.log else None
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    print(f"GPU Mission Control: http://localhost:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
