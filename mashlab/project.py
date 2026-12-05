"""Project layout abstraction supporting both the 2009 study mix and new mixes (e.g., 2026).

Project "2009" maps cleanly to the existing root layout (songs.json, audio/, analysis/)
without moving any downloaded WAVs or stems.
Named projects (e.g., "2026") live under projects/<name>/ with the same internal structure.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IGNORED_DIRS = {"_tmp", "_bad", "__pycache__", "cache"}


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


@dataclass(frozen=True)
class Project:
    name: str
    root: Path
    songs_json: Path
    audio_dir: Path
    analysis_dir: Path
    tools_dir: Path

    @classmethod
    def load(cls, name: str = "2009") -> "Project":
        if name in ("2009", "default", ""):
            return cls(
                name="2009",
                root=ROOT,
                songs_json=ROOT / "songs.json",
                audio_dir=ROOT / "audio",
                analysis_dir=ROOT / "analysis",
                tools_dir=ROOT / "tools",
            )
        pdir = ROOT / "projects" / name
        return cls(
            name=name,
            root=pdir,
            songs_json=pdir / "songs.json",
            audio_dir=pdir / "audio",
            analysis_dir=pdir / "analysis",
            tools_dir=ROOT / "tools",
        )

    @property
    def mashup_dir(self) -> Path:
        return self.audio_dir / "mashup"

    @property
    def sources_dir(self) -> Path:
        return self.audio_dir / "sources"

    @property
    def stems_dir(self) -> Path:
        return self.audio_dir / "stems"

    @property
    def beats_dir(self) -> Path:
        return self.analysis_dir / "beats"

    @property
    def lyrics_dir(self) -> Path:
        return self.analysis_dir / "lyrics"

    @property
    def cache_dir(self) -> Path:
        return self.analysis_dir / "cache"

    @property
    def decode_dir(self) -> Path:
        return self.analysis_dir / "unified"

    @property
    def editor_dir(self) -> Path:
        return self.analysis_dir / "editor"

    def ensure_dirs(self) -> None:
        for d in (
            self.mashup_dir,
            self.sources_dir,
            self.stems_dir,
            self.beats_dir,
            self.lyrics_dir,
            self.cache_dir,
            self.decode_dir,
            self.editor_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def load_songs(self) -> dict:
        if not self.songs_json.exists():
            return {"mashup": None, "sources": [], "master": {"bpm": 128.0, "key": "C major"}}
        with open(self.songs_json, "r", encoding="utf-8") as f:
            return json.load(f)

    def source_meta(self) -> dict[str, dict]:
        data = self.load_songs()
        return {str(s["id"]): s for s in data.get("sources", [])}

    def track_id_map(self) -> dict[str, dict]:
        """Map full track stem name (e.g. '01_poker_face') -> song metadata dict."""
        meta = self.source_meta()
        out: dict[str, dict] = {}
        for t in self.source_tracks():
            sid = t.split("_", 1)[0]
            if sid in meta:
                out[t] = meta[sid]
            else:
                out[t] = {"id": sid, "title": t, "artist": ""}
        return out

    def stem_root(self, model: str = "htdemucs") -> Path:
        return self.stems_dir / model

    def has_roformer(self, track: str) -> bool:
        return (self.stems_dir / "roformer" / track / "vocals.wav").exists()

    def has_all_roformer(self, tracks: list[str] | None = None) -> bool:
        tlist = tracks if tracks is not None else self.source_tracks()
        return bool(tlist) and all(self.has_roformer(t) for t in tlist)

    def vocal_stem_path(self, track: str, prefer: str = "consistent", pool: list[str] | None = None) -> Path:
        """Resolve vocal stem path.

        prefer='consistent': uses roformer ONLY if mashup + all sources have roformer stems,
            otherwise uses htdemucs everywhere (avoids query/reference model mismatch!).
        prefer='best': uses roformer whenever available for that track (best audio quality for rendering).
        prefer='roformer' | 'htdemucs': forces the chosen model (falls back to htdemucs if missing).
        """
        ro = self.stems_dir / "roformer" / track / "vocals.wav"
        dm = self.stems_dir / "htdemucs" / track / "vocals.wav"
        if prefer == "htdemucs":
            return dm if dm.exists() else ro
        if prefer in ("roformer", "best"):
            return ro if ro.exists() else dm
        # consistent mode
        check = list(pool) if pool is not None else self.source_tracks()
        mash = self.mashup_track()
        if mash:
            check = [mash, *check]
        if ro.exists() and self.has_all_roformer(check):
            return ro
        return dm if dm.exists() else ro

    def inst_stem_paths(self, track: str, include_drums: bool = False, prefer: str = "htdemucs") -> list[Path]:
        if prefer == "roformer" and include_drums:
            ro = self.stems_dir / "roformer" / track / "instrumental.wav"
            if ro.exists():
                return [ro]
        dm = self.stems_dir / "htdemucs" / track
        parts = ("drums", "bass", "other") if include_drums else ("bass", "other")
        return [dm / f"{p}.wav" for p in parts if (dm / f"{p}.wav").exists()]

    def mashup_wav(self) -> Path | None:
        if not self.mashup_dir.exists():
            return None
        wavs = sorted(p for p in self.mashup_dir.glob("*.wav") if not p.name.startswith("_"))
        return wavs[0] if wavs else None

    def mashup_track(self) -> str | None:
        w = self.mashup_wav()
        if w:
            return w.stem
        dm = self.stem_root("htdemucs")
        if dm.exists():
            for d in sorted(dm.iterdir()):
                if d.is_dir() and d.name not in IGNORED_DIRS and d.name.startswith("00_"):
                    return d.name
        return None

    def source_wavs(self) -> list[Path]:
        if not self.sources_dir.exists():
            return []
        return sorted(p for p in self.sources_dir.glob("*.wav") if not p.name.startswith("_"))

    def source_tracks(self) -> list[str]:
        """List all valid source track names (excluding mashup '00_*' and ignored dirs)."""
        tracks: set[str] = set()
        for model in ("htdemucs", "roformer"):
            d = self.stem_root(model)
            if d.exists():
                for p in d.iterdir():
                    if p.is_dir() and p.name not in IGNORED_DIRS and not p.name.startswith("00_"):
                        if (p / "vocals.wav").exists():
                            tracks.add(p.name)
        if not tracks:
            for w in self.source_wavs():
                tracks.add(w.stem)
        return sorted(tracks)

    def all_audio_files(self) -> list[Path]:
        out = []
        mw = self.mashup_wav()
        if mw:
            out.append(mw)
        out.extend(self.source_wavs())
        return out
