"""Web Mashup Studio server: multi-project DAW for both studying 2009 and creating the 2026 mix.

Usage:
  .venv/bin/python scripts/editor_server.py --project 2009 [--port 8801]
  .venv/bin/python scripts/editor_server.py --project 2026 [--port 8802]

Fixes & upgrades over legacy editor_server.py:
- Multi-project support (2009 study mode with Original A/B, or 2026 Creation Mode).
- Loads the unified decoder output (analysis/unified/cues.json) or planner draft (cues_draft.json).
- Per-key locking & atomic file writes (fixes WAV corruption & thundering-herd races).
- Strict track/layer allowlist validation (fixes path traversal vulnerabilities).
- Uses precomputed float32 SongFFTIndex for <500ms /api/rematch across all 25 songs.
- Context-padded formant-preserving Rubber Band rendering + stereo mastered export
  (vocal HPF + sidechain ducking + soft limiter + separate stems).
- Instant cross-song lyric search (/api/lyrics_search) & thematic hook discovery (/api/themes)
  with pre-computed Master Key / Master BPM transposition & stretch ratios.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project
from mashlab.audio import (
    SR_RENDER,
    audio_duration,
    load_audio,
    load_layer,
    mix_and_master,
    polish_vocals,
    render_clip,
    render_clips_parallel,
    spectral_fit,
)
from mashlab.cqt import FPS, SongFFTIndex, build_song_index, cached_cqt
from mashlab.lyrics import LyricIndex
from mashlab.project import ROOT
from mashlab.tempo import (
    NOTES,
    best_semitone_shift,
    best_tempo_ratio,
    load_beats,
    parse_key,
    precise_bpm,
    tempo_ratios,
)

PAGE = ROOT / "viz" / "editor.html"
ALLOWED_LAYERS = {"vocals", "inst", "drums", "bass", "other"}


class KeyedLRU:
    """Thread-safe LRU cache with per-key locking to eliminate duplicate computation / races."""

    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self._data: OrderedDict = OrderedDict()
        self._meta_lock = threading.Lock()
        self._key_locks: dict = {}

    def get_or(self, key, fn):
        with self._meta_lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
            klock = self._key_locks.setdefault(key, threading.Lock())
        with klock:
            with self._meta_lock:
                if key in self._data:
                    self._data.move_to_end(key)
                    return self._data[key]
            val = fn()
            with self._meta_lock:
                self._data[key] = val
                self._data.move_to_end(key)
                while len(self._data) > self.maxsize:
                    self._data.popitem(last=False)
                self._key_locks.pop(key, None)
            return val


class StudioState:
    def __init__(self, project_name: str):
        self.proj = Project.load(project_name)
        self.proj.ensure_dirs()
        self.cache_dir = self.proj.editor_dir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.mash = self.proj.mashup_track()
        self.tracks = self.proj.source_tracks()
        self.track_set = set(self.tracks)

        # Master key / BPM (from plan.json, songs.json, or reference mashup beats)
        sdata = self.proj.load_songs()
        plan_path = self.proj.analysis_dir / "plan.json"
        self.plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {}
        master_cfg = sdata.get("master") or {}
        if self.mash and (self.proj.beats_dir / f"{self.mash}.json").exists():
            self.master_bpm = round(precise_bpm(self.proj, self.mash), 3)
        else:
            self.master_bpm = float(self.plan.get("master_bpm", master_cfg.get("bpm", 128.0)))
        self.master_key = str(self.plan.get("master_key", master_cfg.get("key", "D major" if project_name == "2009" else "C major")))
        self.master_duration = float(
            audio_duration(self.proj.mashup_wav()) if self.proj.mashup_wav() else master_cfg.get("duration", 240.0)
        )

        # Caches
        self.audio_cache = KeyedLRU(48)
        self.index_cache = KeyedLRU(64)
        self.render_cache = KeyedLRU(500)
        self.file_locks: dict[str, threading.Lock] = {}
        self._fl_lock = threading.Lock()

        # Preload lyric index for instant search
        self.lyrics = LyricIndex(self.proj, self.tracks)
        self.features = self._load_features()

    def _load_features(self) -> dict[str, dict]:
        fcsv = self.proj.analysis_dir / "features.csv"
        out: dict[str, dict] = {}
        if fcsv.exists():
            df = pd.read_csv(fcsv)
            if "track" not in df.columns and "file" in df.columns:
                df["track"] = df["file"].str.replace(r"\.wav$", "", regex=True)
            for r in df.itertuples():
                out[str(r.track)] = {
                    "bpm": float(r.bpm),
                    "key": str(r.key),
                    "camelot": str(r.camelot),
                    "key_conf": float(getattr(r, "key_conf", 0.5)),
                }
        return out

    def ensure_cached_file(self, name: str, writer) -> Path:
        p = self.cache_dir / name
        if p.exists():
            return p
        with self._fl_lock:
            lk = self.file_locks.setdefault(name, threading.Lock())
        with lk:
            if not p.exists():
                tmp = p.with_suffix(".tmp.wav")
                writer(tmp)
                tmp.replace(p)
        return p

    def src_audio(self, track: str, layer: str, mono: bool = True) -> np.ndarray:
        def _load():
            include_drums = layer == "inst"
            return load_layer(
                self.proj,
                track,
                layer,
                sr=SR_RENDER,
                mono=mono,
                include_drums=include_drums,
                prefer_stems="best" if layer == "vocals" else "htdemucs",
            )
        return self.audio_cache.get_or((track, layer, mono), _load)

    def mash_audio(self, layer: str) -> np.ndarray | None:
        if not self.mash:
            return None

        def _load():
            return load_layer(
                self.proj,
                self.mash,
                layer,
                sr=SR_RENDER,
                mono=True,
                include_drums=(layer == "inst"),
                prefer_stems="best" if layer == "vocals" else "htdemucs",
            )
        return self.audio_cache.get_or(("MASH", layer), _load)

    def orig_inst_file(self) -> Path | None:
        if not self.mash:
            return None
        return self.ensure_cached_file(
            "orig_inst.wav",
            lambda p: sf.write(str(p), self.mash_audio("inst"), SR_RENDER, subtype="PCM_16"),
        )

    def song_index(self, track: str, layer: str) -> SongFFTIndex:
        idx_layer = "vocals" if layer == "vocals" else "inst"
        key = (track, idx_layer, round(self.master_bpm, 2))
        return self.index_cache.get_or(
            key,
            lambda: build_song_index(
                self.proj,
                track,
                idx_layer,
                self.master_bpm,
                fine_steps=(1.0,),
                include_drums=False,
                prefer_stems="consistent" if idx_layer == "vocals" else "htdemucs",
                max_query_frames=600,
            ),
        )

    def render_mono(
        self,
        track: str,
        layer: str,
        src: float,
        dur: float,
        ratio: float,
        semis: float,
        formant: bool = True,
        fade_in: float = 0.01,
        fade_out: float = 0.01,
        hp_hz: float | None = None,
        lp_hz: float | None = None,
        echo: float = 0.0,
    ) -> np.ndarray:
        use_fmt = bool(formant) and layer == "vocals"
        key = (
            track,
            layer,
            round(src, 3),
            round(dur, 4),
            round(ratio, 4),
            round(semis, 2),
            use_fmt,
            round(fade_in, 3),
            round(fade_out, 3),
            hp_hz,
            lp_hz,
            round(echo, 2),
        )
        def _do_render():
            r = render_clip(
                self.src_audio(track, layer, mono=True),
                SR_RENDER,
                src,
                dur,
                ratio,
                semis,
                context_s=0.25,
                fade_in_s=fade_in,
                fade_out_s=fade_out,
                formant=use_fmt,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
                echo=echo,
                bpm=self.master_bpm,
            )
            if layer == "vocals":
                r = polish_vocals(r, SR_RENDER)
            return r

        return self.render_cache.get_or(key, _do_render)

    def fit_against_orig(self, layer: str, start: float, rendered: np.ndarray) -> tuple[float, float]:
        tgt = self.mash_audio("vocals" if layer == "vocals" else "inst")
        if tgt is None:
            return 1.0, -1.0
        a = max(0, int(round(start * SR_RENDER)))
        seg = tgt[a : a + len(rendered)]
        if len(seg) < 512:
            return 1.0, 0.0
        return spectral_fit(seg, rendered)

    def songs_meta(self) -> list[dict]:
        meta = self.proj.track_id_map()
        compat_by_t = {c["track"]: c for c in self.plan.get("compatibility", [])}
        tgt_tonic, tgt_mode = parse_key(self.master_key)
        out = []
        for i, t in enumerate(self.tracks):
            m = meta.get(t, {})
            f = self.features.get(t, {})
            if (self.proj.beats_dir / f"{t}.json").exists():
                b = precise_bpm(self.proj, t)
            else:
                b = f.get("bpm", 120.0)
            key_str = f.get("key", "C major")
            st, sm = parse_key(key_str)
            rec_semis = best_semitone_shift(st, sm, tgt_tonic, tgt_mode)
            rec_ratio = best_tempo_ratio(b, self.master_bpm)
            c = compat_by_t.get(t, {})
            out.append(
                {
                    "track": t,
                    "title": m.get("title", t),
                    "artist": m.get("artist", ""),
                    "bpm": round(b, 2),
                    "key": key_str,
                    "camelot": f.get("camelot", ""),
                    "rec_semis": int(rec_semis),
                    "rec_ratio": round(rec_ratio, 4),
                    "bed_score": c.get("bed_score"),
                    "ratios": [round(r, 4) for r in tempo_ratios(self.master_bpm, b)],
                    "idx": i,
                }
            )
        return out

    def initial_cues(self) -> tuple[list[dict], str]:
        edited = self.proj.editor_dir / "cues_edited.json"
        if edited.exists():
            return json.loads(edited.read_text(encoding="utf-8"))["cues"], "saved edits"
        unified = self.proj.decode_dir / "cues.json"
        if unified.exists():
            return json.loads(unified.read_text(encoding="utf-8"))["cues"], "unified decoder"
        draft = self.proj.editor_dir / "cues_draft.json"
        if draft.exists():
            return json.loads(draft.read_text(encoding="utf-8"))["cues"], "2026 planner draft"
        return [], "blank canvas"

    def session_payload(self) -> dict:
        if self.mash and (self.proj.beats_dir / f"{self.mash}.json").exists():
            b = load_beats(self.proj, self.mash)
            beats, downbeats = b["beats"], b["downbeats"]
        else:
            bd = 60.0 / self.master_bpm
            beats = [round(i * bd, 4) for i in range(int(self.master_duration / bd) + 1)]
            downbeats = beats[::4]

        cues, origin = self.initial_cues()
        lyrics = []
        lt_csv = self.proj.analysis_dir / "lyrics_timeline.csv"
        if lt_csv.exists():
            lyr = pd.read_csv(lt_csv, dtype={"song_id": str}).fillna({"song_id": ""})
            lyrics = [
                {"start": r.mash_start, "end": r.mash_end, "words": r.words, "song": r.song_id, "title": r.song}
                for r in lyr.itertuples()
            ]
        seams_path = self.proj.editor_dir / "acestep_seams.json"
        acestep_seams = json.loads(seams_path.read_text(encoding="utf-8")) if seams_path.exists() else None
        has_acestep = bool(sorted(self.proj.editor_dir.glob("export_master_acestep_seams_*.wav")))
        return {
            "project": self.proj.name,
            "has_original": bool(self.mash and self.proj.mashup_wav()),
            "has_acestep": has_acestep,
            "acestep_seams": acestep_seams,
            "duration": round(self.master_duration, 3),
            "bpm": round(self.master_bpm, 3),
            "master_key": self.master_key,
            "available_keys": [f"{n} major" for n in NOTES] + [f"{n} minor" for n in NOTES],
            "beats": beats,
            "downbeats": downbeats,
            "songs": self.songs_meta(),
            "cues": cues,
            "cues_origin": origin,
            "lyrics": lyrics,
            "themes": self.plan.get("shared_lyric_themes") or self.lyrics.shared_themes(min_songs=3, top_k=25),
        }

    def rematch(self, layer: str, t0: float, t1: float, track: str | None = None) -> dict:
        if not self.mash:
            return {"error": "Re-match requires a reference mashup track (use Lyric Search or Song Pool in creation mode)."}
        idx_layer = "vocals" if layer == "vocals" else "inst"
        M = cached_cqt(self.proj, self.mash, idx_layer, prefer_stems="consistent" if idx_layer == "vocals" else "htdemucs")
        f0, f1 = max(0, int(round(t0 * FPS))), min(M.shape[1], int(round(t1 * FPS)))
        Q = M[:, f0:f1]
        if Q.shape[1] < 8:
            return {"error": "Clip too short to match (needs ~0.1 s)"}

        if track:
            if track not in self.track_set:
                return {"error": "Unknown track"}
            m = self.song_index(track, idx_layer).query(Q, integer_only=True)
            return {
                "results": [
                    {
                        "track": track,
                        "score": round(m["score"], 3),
                        "src": round(m["src_time"], 3),
                        "semis": round(m["semitones"], 1),
                        "ratio": round(m["ratio"], 4),
                    }
                ]
            }

        # Parallel indexed search across ALL 25 songs (<500ms!)
        with ThreadPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(lambda t: (t, self.song_index(t, idx_layer).query(Q, integer_only=True)), self.tracks))
        out = [
            {
                "track": t,
                "score": round(m["score"], 3),
                "src": round(m["src_time"], 3),
                "semis": round(m["semitones"], 1),
                "ratio": round(m["ratio"], 4),
            }
            for t, m in res
        ]
        out.sort(key=lambda r: -r["score"])
        return {"results": out[:8]}

    def export_mix(self, cues: list[dict], duck_db: float = 2.5) -> dict:
        active = [c for c in cues if not c.get("muted") and c.get("track") in self.track_set]
        end_t = max([self.master_duration] + [float(c["end"]) for c in active])
        n = int(round(end_t * SR_RENDER))
        voc_bus = np.zeros((n, 2), dtype=np.float32)
        inst_bus = np.zeros((n, 2), dtype=np.float32)

        # Render stereo clips in parallel
        jobs = []
        meta = []
        for c in active:
            layer = c["layer"] if c.get("layer") in ALLOWED_LAYERS else "vocals"
            dur = max(0.02, float(c["end"]) - float(c["start"]))
            y = self.src_audio(c["track"], layer, mono=False)
            jobs.append(
                {
                    "y": y,
                    "sr": SR_RENDER,
                    "src_time": float(c["src"]),
                    "dur_out": dur,
                    "ratio": float(c["ratio"]),
                    "semis": float(c["semis"]),
                    "context_s": 0.25,
                    "fade_in_s": float(c.get("fade_in", 0.015)),
                    "fade_out_s": float(c.get("fade_out", 0.025)),
                    "formant": bool(c.get("formant", True)) and layer == "vocals",
                    "hp_hz": c.get("hp_hz"),
                    "lp_hz": c.get("lp_hz"),
                    "echo": float(c.get("echo", 0.0)),
                    "bpm": self.master_bpm,
                    "pan": float(c.get("pan", 0.0)),
                }
            )
            meta.append((c, layer))

        rendered = render_clips_parallel(jobs)
        for (c, layer), r in zip(meta, rendered):
            g = float(c.get("auto_gain", 1.0)) * float(10.0 ** (float(c.get("gain_db", 0.0)) / 20.0))
            a = max(0, int(round(float(c["start"]) * SR_RENDER)))
            take = min(len(r), max(0, n - a))
            if take <= 0:
                continue
            bus = voc_bus if layer == "vocals" else inst_bus
            bus[a : a + take] += g * r[:take]

        master = mix_and_master(voc_bus, inst_bus, sr=SR_RENDER, duck_db=duck_db)
        stamp = time.strftime("%H%M%S")
        ed = self.proj.editor_dir
        ed.mkdir(parents=True, exist_ok=True)
        p_master = ed / f"export_master_{stamp}.wav"
        p_voc = ed / f"export_vocals_{stamp}.wav"
        p_inst = ed / f"export_inst_{stamp}.wav"
        voc_polished = polish_vocals(voc_bus, SR_RENDER) if np.any(voc_bus) else voc_bus
        sf.write(str(p_master), master, SR_RENDER, subtype="PCM_16")
        sf.write(str(p_voc), voc_polished * (0.9 / (float(np.max(np.abs(voc_polished))) + 1e-9)), SR_RENDER, subtype="PCM_16")
        sf.write(str(p_inst), inst_bus * (0.9 / (float(np.max(np.abs(inst_bus))) + 1e-9)), SR_RENDER, subtype="PCM_16")
        paths = [str(p_master), str(p_voc), str(p_inst)]

        if self.mash and self.proj.mashup_wav():
            orig, _ = load_audio(self.proj.mashup_wav(), sr=SR_RENDER, mono=True)
            orig = orig[:n]
            orig_n = orig * (0.9 / (float(np.max(np.abs(orig))) + 1e-9))
            m_mono = master.mean(axis=1)[: len(orig_n)]
            p_ab = ed / f"export_AB_original-left_rebuild-right_{stamp}.wav"
            sf.write(str(p_ab), np.stack([orig_n, m_mono], axis=1), SR_RENDER, subtype="PCM_16")
            paths.append(str(p_ab))
        return {"paths": paths}


def wav_bytes(y: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, SR_RENDER, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    state: StudioState = None  # type: ignore

    def log_message(self, *args):
        pass

    def send_resp(self, code: int, body, ctype: str = "application/json", headers: dict | None = None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def serve_file(self, path: Path, ctype: str):
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].partition("-")
            start = int(a) if a else 0
            end = min(int(b), size - 1) if b else size - 1
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        st = self.state
        try:
            if u.path in ("/", "/index.html"):
                return self.send_resp(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/session":
                return self.send_resp(200, st.session_payload())
            if u.path == "/api/words":
                track = q.get("track", [""])[0]
                if track not in st.track_set:
                    return self.send_resp(400, {"error": "unknown track"})
                ws = st.lyrics.words_by_track.get(track, [])
                return self.send_resp(200, [{"t": w["text"], "s": round(w["s"], 3), "e": round(w["e"], 3)} for w in ws])
            if u.path == "/api/lyrics_search":
                query = q.get("q", [""])[0].strip()
                hits = st.lyrics.search_phrase(query, context_words=4, limit=80)
                smeta = {s["track"]: s for s in st.songs_meta()}
                downs_cache: dict[str, np.ndarray] = {}
                for h in hits:
                    tr = h["track"]
                    sm = smeta.get(tr, {})
                    h["title"] = sm.get("title", tr)
                    h["artist"] = sm.get("artist", "")
                    h["rec_semis"] = sm.get("rec_semis", 0)
                    h["rec_ratio"] = sm.get("rec_ratio", 1.0)
                    if tr not in downs_cache and (st.proj.beats_dir / f"{tr}.json").exists():
                        downs_cache[tr] = np.asarray(load_beats(st.proj, tr).get("downbeats", []), dtype=np.float64)
                    downs = downs_cache.get(tr)
                    if downs is not None and len(downs) > 0:
                        sb = 60.0 / max(40.0, float(sm.get("bpm", 120.0)))
                        idx_db = int(np.argmin(np.abs(downs - float(h["start"]))))
                        pb = ((float(h["start"]) - float(downs[idx_db])) / sb + 1.25) % 4.0 - 1.25
                        h["phase_beats"] = round(float(pb), 3)
                    else:
                        h["phase_beats"] = 0.0
                return self.send_resp(200, {"query": query, "hits": hits})
            if u.path == "/api/themes":
                return self.send_resp(200, {"themes": st.lyrics.shared_themes(min_songs=3, top_k=35)})
            if u.path == "/audio/orig":
                p = st.proj.mashup_wav()
                return self.serve_file(p, "audio/wav") if p else self.send_resp(404, {"error": "no original mashup"})
            if u.path == "/audio/orig_vocals":
                if not st.mash:
                    return self.send_resp(404, {"error": "no original mashup"})
                return self.serve_file(st.proj.vocal_stem_path(st.mash, prefer="best"), "audio/wav")
            if u.path == "/audio/orig_inst":
                p = st.orig_inst_file()
                return self.serve_file(p, "audio/wav") if p else self.send_resp(404, {"error": "no original mashup"})
            if u.path == "/audio/acestep_seams":
                files = sorted(st.proj.editor_dir.glob("export_master_acestep_seams_*.wav"))
                return self.serve_file(files[-1], "audio/wav") if files else self.send_resp(404, {"error": "no acestep seams"})
            if u.path == "/audio/acestep_hybrid":
                files = sorted(st.proj.editor_dir.glob("export_master_acestep_hybrid_*.wav"))
                return self.serve_file(files[-1], "audio/wav") if files else self.send_resp(404, {"error": "no acestep hybrid"})
            if u.path == "/audio/acestep_inst":
                files = sorted(st.proj.editor_dir.glob("export_inst_acestep_*.wav"))
                return self.serve_file(files[-1], "audio/wav") if files else self.send_resp(404, {"error": "no acestep inst"})
            if u.path == "/audio/source":
                track = q.get("track", [""])[0]
                layer = q.get("layer", ["vocals"])[0]
                if track not in st.track_set or layer not in ALLOWED_LAYERS:
                    return self.send_resp(400, {"error": "invalid track or layer"})
                p = st.ensure_cached_file(
                    f"src_{track}_{layer}.wav",
                    lambda fp: sf.write(str(fp), st.src_audio(track, layer, mono=True), SR_RENDER, subtype="PCM_16"),
                )
                return self.serve_file(p, "audio/wav")
            self.send_resp(404, {"error": "not found"})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        u = urlparse(self.path)
        st = self.state
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        try:
            if u.path == "/api/render":
                track = body.get("track", "")
                layer = body.get("layer", "vocals")
                if track not in st.track_set or layer not in ALLOWED_LAYERS:
                    return self.send_resp(400, {"error": "invalid track or layer"})
                dur = max(0.02, float(body["end"]) - float(body["start"]))
                r = st.render_mono(
                    track,
                    layer,
                    float(body["src"]),
                    dur,
                    float(body["ratio"]),
                    float(body["semis"]),
                    formant=bool(body.get("formant", True)),
                    fade_in=float(body.get("fade_in", 0.01)),
                    fade_out=float(body.get("fade_out", 0.01)),
                    hp_hz=body.get("hp_hz"),
                    lp_hz=body.get("lp_hz"),
                    echo=float(body.get("echo", 0.0)),
                )
                g, ex = st.fit_against_orig(layer, float(body["start"]), r)
                return self.send_resp(
                    200,
                    wav_bytes(r),
                    "audio/wav",
                    {"X-Gain": f"{g:.4f}", "X-Fit": f"{ex:.4f}", "Access-Control-Expose-Headers": "X-Gain, X-Fit"},
                )
            if u.path == "/api/rematch":
                return self.send_resp(200, st.rematch(body["layer"], float(body["start"]), float(body["end"]), body.get("track")))
            if u.path == "/api/master":
                if "bpm" in body:
                    st.master_bpm = max(60.0, min(200.0, float(body["bpm"])))
                if "master_key" in body:
                    parse_key(str(body["master_key"]))
                    st.master_key = str(body["master_key"])
                return self.send_resp(200, {"bpm": st.master_bpm, "master_key": st.master_key, "songs": st.songs_meta()})
            if u.path == "/api/save":
                ed = st.proj.editor_dir
                ed.mkdir(parents=True, exist_ok=True)
                cues = body["cues"]
                (ed / "cues_edited.json").write_text(
                    json.dumps(
                        {
                            "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "master_bpm": st.master_bpm,
                            "master_key": st.master_key,
                            "cues": cues,
                        },
                        indent=1,
                    ),
                    encoding="utf-8",
                )
                if cues:
                    pd.DataFrame(cues).to_csv(ed / "cues_edited.csv", index=False)
                return self.send_resp(200, {"path": str(ed / "cues_edited.json")})
            if u.path == "/api/reset":
                p = st.proj.editor_dir / "cues_edited.json"
                if p.exists():
                    p.rename(st.proj.editor_dir / f"cues_edited_backup_{time.strftime('%H%M%S')}.json")
                return self.send_resp(200, {"ok": True})
            if u.path == "/api/export":
                return self.send_resp(200, st.export_mix(body["cues"], duck_db=float(body.get("duck_db", 2.5))))
            self.send_resp(404, {"error": "not found"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self.send_resp(500, {"error": repr(e)})


def main() -> None:
    ap = argparse.ArgumentParser(description="Mashup Studio DAW server (2009 study or 2026 creation).")
    ap.add_argument("--project", default="2009", help="Project name (2009 or 2026)")
    ap.add_argument("--port", type=int, default=8801)
    args = ap.parse_args()

    state = StudioState(args.project)
    if state.mash:
        state.orig_inst_file()
    Handler.state = state
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    mode = "Study + A/B" if state.mash else "Creation Mode"
    print(f"Mashup Studio [{args.project} · {mode}] @ {state.master_bpm} BPM / {state.master_key}: http://localhost:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
