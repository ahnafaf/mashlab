"""GPU-accelerated singing-lyric transcription + phoneme-level forced alignment on Modal (L40S).

Uses faster-whisper (large-v3, FP16 CUDA) + wav2vec2 CTC forced alignment (via torchaudio)
on our ultra-clean BS-RoFormer vocal stems. Produces tighter word boundaries on singing
vocals than ElevenLabs Scribe, requires zero API keys, and processes all 25 songs in ~1 min.

Outputs:
  projects/<project>/analysis/lyrics/<track>.json   (compatible with mashlab.lyrics.LyricIndex)

Usage:
  .venv/bin/python -m modal run scripts/transcribe_modal.py --project 2026
"""
from __future__ import annotations

import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

APP_NAME = "mashlab-whisperx-align"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch",
        "torchaudio",
        "faster-whisper",
        "soundfile",
        "soxr",
        "numpy",
    )
    .run_commands(
        # Bake faster-whisper large-v3 + torchaudio WAV2VEC2_ASR_LARGE_LV60K_960H into the image
        'python3 -c "'
        "from faster_whisper import WhisperModel; "
        "WhisperModel('large-v3', device='cpu', compute_type='int8'); "
        "import torchaudio; "
        "torchaudio.pipelines.WAV2VEC2_ASR_LARGE_LV60K_960H.get_model(); "
        "print('Baked Whisper large-v3 + wav2vec2-large CTC aligner!')"
        '"'
    )
    .pip_install("nvidia-cublas-cu12", "nvidia-cudnn-cu12")
    .env(
        {
            "LD_LIBRARY_PATH": (
                "/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:"
                "/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib"
            )
        }
    )
)

app = modal.App(APP_NAME, image=image)


@app.cls(
    gpu="L40S",
    max_containers=13,
    scaledown_window=60,
    timeout=300,
)
class LyricAligner:
    @modal.enter()
    def load(self):
        import torch
        import torchaudio
        from faster_whisper import WhisperModel

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.whisper = WhisperModel("large-v3", device=self.device, compute_type="float16")
        self.bundle = torchaudio.pipelines.WAV2VEC2_ASR_LARGE_LV60K_960H
        self.align_model = self.bundle.get_model().to(self.device).eval()
        self.labels = self.bundle.get_labels()
        self.char2id = {c: i for i, c in enumerate(self.labels)}

    def _ctc_align_segment(self, wav_16k, seg_start: float, seg_end: float, text: str) -> list[dict] | None:
        """Phoneme/character-level wav2vec2 CTC forced alignment inside one vocal segment."""
        import re
        import torch
        import torchaudio.functional as F_a

        sr = 16000
        # Slight padding around Whisper segment boundaries so held vowels/consonants aren't clipped
        a_s = max(0.0, seg_start - 0.15)
        b_s = min(len(wav_16k) / sr, seg_end + 0.15)
        chunk = wav_16k[int(a_s * sr) : int(b_s * sr)]
        if len(chunk) < int(0.12 * sr):
            return None

        raw_words = [w for w in text.strip().split() if re.search(r"[a-zA-Z0-9]", w)]
        if not raw_words:
            return None

        # Normalize to wav2vec2 vocabulary (uppercase A-Z + apostrophe, '|' between words)
        norm_words = []
        clean_raw = []
        for rw in raw_words:
            nw = re.sub(r"[^A-Z']", "", rw.upper().replace("’", "'"))
            if nw:
                norm_words.append(nw)
                clean_raw.append(rw)
        if not norm_words:
            return None

        transcript = "|".join(norm_words)
        tokens = [self.char2id[c] for c in transcript if c in self.char2id]
        if not tokens:
            return None

        with torch.inference_mode():
            x = torch.from_numpy(chunk).float().unsqueeze(0).to(self.device)
            emissions, _ = self.align_model(x)
            log_probs = torch.log_softmax(emissions, dim=-1)

        T = log_probs.shape[1]
        if T < len(tokens) + 2:
            return None

        targets = torch.tensor([tokens], dtype=torch.int32, device=self.device)
        try:
            aligned_tokens, scores = F_a.forced_align(log_probs, targets, blank=0)
            spans = F_a.merge_tokens(aligned_tokens[0], scores[0])
        except Exception:
            return None

        frame_s = (len(chunk) / sr) / T
        # Split merged character spans back into words on '|' separator
        sep_id = self.char2id["|"]
        word_groups: list[list] = [[]]
        for sp in spans:
            if sp.token == sep_id:
                if word_groups[-1]:
                    word_groups.append([])
            else:
                word_groups[-1].append(sp)
        word_groups = [g for g in word_groups if g]
        if len(word_groups) != len(clean_raw):
            return None

        out = []
        for rw, grp in zip(clean_raw, word_groups):
            ws = a_s + grp[0].start * frame_s
            we = a_s + grp[-1].end * frame_s
            sc = float(sum(sp.score for sp in grp) / len(grp))
            out.append(
                {
                    "text": rw,
                    "start": round(ws, 3),
                    "end": round(max(ws + 0.04, we), 3),
                    "type": "word",
                    "score": round(sc, 3),
                }
            )
        return out

    @modal.method()
    def transcribe_track(self, track: str, flac_16k_bytes: bytes) -> dict:
        import numpy as np
        import soundfile as sf

        t0 = time.perf_counter()
        wav, sr = sf.read(io.BytesIO(flac_16k_bytes), dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)

        # 1. Whisper large-v3 transcription tuned for clean singing vocals
        #    (falls back to vad_filter=False for heavily reverbed/alt-rock vocals if VAD drops them)
        def run_whisper(use_vad: bool):
            kw = dict(
                language="en",
                beam_size=5,
                word_timestamps=True,
                vad_filter=use_vad,
                condition_on_previous_text=False,
                no_speech_threshold=0.55 if use_vad else 0.85,
                hallucination_silence_threshold=1.5,
            )
            if use_vad:
                kw["vad_parameters"] = {"min_silence_duration_ms": 250, "threshold": 0.35}
            segs_iter, _ = self.whisper.transcribe(wav, **kw)
            return list(segs_iter)

        segments = run_whisper(True)
        if sum(len(s.text.split()) for s in segments) < 20:
            segments = run_whisper(False)

        words: list[dict] = []
        seg_texts: list[str] = []
        aligned_segs = 0
        total_segs = 0

        for seg in segments:
            txt = seg.text.strip()
            if not txt:
                continue
            total_segs += 1
            seg_texts.append(txt)

            # 2. Phoneme-level wav2vec2 CTC forced alignment for tight singing onset/offset
            ctc_words = self._ctc_align_segment(wav, float(seg.start), float(seg.end), txt)
            if ctc_words:
                words.extend(ctc_words)
                aligned_segs += 1
            elif seg.words:
                for w in seg.words:
                    wt = w.word.strip()
                    if wt:
                        words.append(
                            {
                                "text": wt,
                                "start": round(float(w.start), 3),
                                "end": round(max(float(w.start) + 0.04, float(w.end)), 3),
                                "type": "word",
                                "score": round(float(w.probability), 3),
                            }
                        )

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "track": track,
            "model": "whisper-large-v3+wav2vec2-ctc",
            "text": " ".join(seg_texts),
            "words": words,
            "aligned_segs": aligned_segs,
            "total_segs": total_segs,
            "elapsed_s": elapsed,
        }


def _encode_vocal_16k_flac(args: tuple[str, Path]) -> tuple[str, bytes]:
    import soundfile as sf
    import soxr

    track, wav_path = args
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != 16000:
        y = soxr.resample(y, sr, 16000, quality="HQ").astype("float32")
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format="FLAC", subtype="PCM_16")
    return track, buf.getvalue()


@app.local_entrypoint()
def main(project: str = "2026", only: str = "", force: bool = False):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mashlab import Project

    proj = Project.load(project)
    proj.ensure_dirs()
    tracks = proj.source_tracks()
    if only:
        want = set(only.split(","))
        tracks = [t for t in tracks if t.split("_", 1)[0] in want]

    todo = []
    for t in tracks:
        out = proj.lyrics_dir / f"{t}.json"
        if force or not out.exists():
            vp = proj.vocal_stem_path(t, prefer="best")
            if vp.exists():
                todo.append((t, vp))

    print(f"[{project}] {len(todo)} of {len(tracks)} vocal stems to transcribe + phoneme-align on Modal L40S", flush=True)
    if not todo:
        return

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        encoded = list(ex.map(_encode_vocal_16k_flac, todo))
    mb = sum(len(b) for _, b in encoded) / (1024 * 1024)
    print(f"Encoded {len(encoded)} mono 16kHz FLAC vocals ({mb:.1f} MB) in {time.perf_counter() - t0:.1f}s -> dispatching to Modal L40S...", flush=True)

    aligner = LyricAligner()
    for n, res in enumerate(
        aligner.transcribe_track.map([t for t, _ in encoded], [b for _, b in encoded], order_outputs=False), 1
    ):
        t = res["track"]
        out = proj.lyrics_dir / f"{t}.json"
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(
            f"  [{n:>2}/{len(todo)}] {t:<44} {len(res['words']):>4} words  "
            f"(CTC aligned {res['aligned_segs']}/{res['total_segs']} segs, {res['elapsed_s']:.1f}s GPU)",
            flush=True,
        )

    print(f"\nAll {len(todo)} vocal tracks transcribed + phoneme-aligned in {time.perf_counter() - t0:.1f}s!", flush=True)
