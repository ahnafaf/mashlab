"""Studio-quality parallel GPU stem separation + beat tracking on Modal (L40S).

Fans all tracks across parallel L40S GPUs with baked model weights:
  1. BS-RoFormer (model_bs_roformer_ep_317_sdr_12.9755.ckpt, overlap=4, batch_size=8)
     -> ultra-clean vocals & instrumental (~13 dB SDR)
  2. htdemucs_ft (4-bag fine-tuned Demucs, in-process CUDA)
     -> isolated drums, bass, other, vocals
  3. Beat This! (ISMIR 2024, in-process CUDA)
     -> beats & downbeats JSON

Uses lossless FLAC for network transfer (~50% smaller than WAV, bit-identical quality),
then decodes directly into the local project's stems/ and beats/ directories.

Usage:
  .venv/bin/python -m modal run scripts/separate_modal.py --project 2026
  .venv/bin/python -m modal run scripts/separate_modal.py --project 2009 --only 01 02
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
APP_NAME = "mashlab-studio-separator"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libsndfile1")
    .pip_install(
        "torch",
        "torchaudio",
        "numpy",
        "scipy",
        "soundfile",
        "soxr",
        "einops",
        "rotary-embedding-torch",
        "demucs",
        "audio-separator[gpu]",
        "git+https://github.com/CPJKU/beat_this.git",
    )
    .run_commands(
        # Bake all 3 studio model checkpoints into the image so cold starts load from local NVMe
        'python3 -c "'
        "import os; os.makedirs('/models', exist_ok=True); "
        "from audio_separator.separator import Separator; "
        "s = Separator(model_file_dir='/models'); "
        f"s.load_model(model_filename='{ROFORMER_MODEL}'); "
        "from demucs.pretrained import get_model; get_model('htdemucs_ft'); "
        "from beat_this.inference import File2Beats; File2Beats(checkpoint_path='final0', device='cpu', dbn=False); "
        "print('All studio models baked into image!')"
        '"'
    )
)

app = modal.App(APP_NAME, image=image)


@app.cls(
    gpu="L40S",
    max_containers=13,
    scaledown_window=60,
    timeout=600,
)
class StudioSeparator:
    @modal.enter()
    def load_models(self):
        import torch
        from audio_separator.separator import Separator
        from beat_this.inference import File2Beats
        from demucs.pretrained import get_model

        self.work_dir = Path(tempfile.mkdtemp(prefix="mashlab_gpu_"))
        self.sep = Separator(
            output_dir=str(self.work_dir),
            output_format="FLAC",
            model_file_dir="/models",
            mdxc_params={"batch_size": 8, "overlap": 4},
        )
        self.sep.load_model(model_filename=ROFORMER_MODEL)
        self.demucs = get_model("htdemucs_ft").cuda().eval()
        self.f2b = File2Beats(checkpoint_path="final0", device="cuda", dbn=False)
        torch.backends.cudnn.benchmark = True

    @modal.method()
    def process_track(self, track: str, flac_bytes: bytes) -> dict:
        import numpy as np
        import soundfile as sf
        import torch
        from demucs.apply import apply_model

        t0 = time.perf_counter()
        td = Path(tempfile.mkdtemp(prefix=f"{track[:16]}_", dir=self.work_dir))
        try:
            in_wav = td / f"{track}.wav"
            y, sr = sf.read(io.BytesIO(flac_bytes), dtype="float32", always_2d=True)
            if y.shape[1] == 1:
                y = np.repeat(y, 2, axis=1)
            sf.write(str(in_wav), y, sr, subtype="PCM_16")

            # 1. BS-RoFormer (overlap=4, full studio vocal/instrumental split)
            outs = self.sep.separate(str(in_wav))
            ro_stems: dict[str, bytes] = {}
            for o in outs:
                p = Path(o) if Path(o).is_absolute() else self.work_dir / o
                key = "vocals" if "(Vocals)" in p.name else "instrumental"
                ro_stems[key] = p.read_bytes()
                p.unlink(missing_ok=True)

            # 2. htdemucs_ft in-process on CUDA (drums / bass / other / vocals)
            wav_t = torch.from_numpy(y.T.copy()).float().cuda()  # (2, samples)
            ref = wav_t.mean(0)
            mu, sd = ref.mean(), ref.std() + 1e-8
            wav_norm = (wav_t - mu) / sd
            with torch.no_grad():
                sources = apply_model(
                    self.demucs,
                    wav_norm[None],
                    device="cuda",
                    shifts=1,
                    split=True,
                    overlap=0.25,
                )[0]
            sources = (sources * sd + mu).clamp(-1.0, 1.0).cpu().numpy()  # (4, 2, N)

            dm_stems: dict[str, bytes] = {}
            for name, arr in zip(self.demucs.sources, sources):
                buf = io.BytesIO()
                sf.write(buf, arr.T, sr, format="FLAC", subtype="PCM_16")
                dm_stems[name] = buf.getvalue()

            # 3. Beat This! on CUDA
            beats, downs = self.f2b(str(in_wav))
            ibi = np.diff(beats)
            valid = ibi[(ibi > 0.2) & (ibi < 2.0)]
            beats_payload = {
                "track": track,
                "beats": np.round(beats, 4).tolist(),
                "downbeats": np.round(downs, 4).tolist(),
                "bpm_median": round(float(60.0 / np.median(valid)), 2) if len(valid) else 120.0,
                "bpm_std": round(float(np.std(60.0 / valid)), 2) if len(valid) else 0.0,
                "n_beats": int(len(beats)),
                "n_bars": int(len(downs)),
                "beats_per_bar": round(float(np.median(np.diff(np.searchsorted(beats, downs)))), 1)
                if len(downs) > 2
                else None,
            }

            elapsed = round(time.perf_counter() - t0, 2)
            return {
                "track": track,
                "roformer": ro_stems,
                "htdemucs": dm_stems,
                "beats": beats_payload,
                "elapsed_s": elapsed,
            }
        finally:
            shutil.rmtree(td, ignore_errors=True)


def _wav_to_flac_bytes(wav_path: Path) -> tuple[str, bytes]:
    import soundfile as sf

    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="FLAC", subtype="PCM_16")
    return wav_path.stem, buf.getvalue()


def _write_result_locally(proj_root: Path, res: dict) -> str:
    import numpy as np
    import soundfile as sf

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mashlab.tempo import precise_bpm_from_beats

    track = res["track"]
    stems_dir = proj_root / "audio" / "stems"
    beats_dir = proj_root / "analysis" / "beats"

    # Write BS-RoFormer stems atomically
    ro_dst = stems_dir / "roformer" / track
    ro_tmp = stems_dir / "roformer" / f".{track}.tmp"
    shutil.rmtree(ro_tmp, ignore_errors=True)
    ro_tmp.mkdir(parents=True, exist_ok=True)
    for name, fbytes in res["roformer"].items():
        y, sr = sf.read(io.BytesIO(fbytes), dtype="float32", always_2d=True)
        sf.write(str(ro_tmp / f"{name}.wav"), y, sr, subtype="PCM_16")
    shutil.rmtree(ro_dst, ignore_errors=True)
    ro_tmp.rename(ro_dst)

    # Write htdemucs_ft stems atomically into htdemucs/ slot (drop-in for mashlab)
    dm_dst = stems_dir / "htdemucs" / track
    dm_tmp = stems_dir / "htdemucs" / f".{track}.tmp"
    shutil.rmtree(dm_tmp, ignore_errors=True)
    dm_tmp.mkdir(parents=True, exist_ok=True)
    for name, fbytes in res["htdemucs"].items():
        y, sr = sf.read(io.BytesIO(fbytes), dtype="float32", always_2d=True)
        sf.write(str(dm_tmp / f"{name}.wav"), y, sr, subtype="PCM_16")
    shutil.rmtree(dm_dst, ignore_errors=True)
    dm_tmp.rename(dm_dst)

    # Write Beat This! JSON with fixed octave-invariant precise_bpm
    bp = res["beats"]
    bp["bpm"] = round(precise_bpm_from_beats(np.asarray(bp["beats"], dtype=np.float64)), 3)
    beats_dir.mkdir(parents=True, exist_ok=True)
    (beats_dir / f"{track}.json").write_text(json.dumps(bp), encoding="utf-8")

    return f"{track:<48} {bp['bpm']:>7.2f} BPM  (GPU {res['elapsed_s']:.1f}s)"


@app.local_entrypoint()
def main(project: str = "2026", only: str = "", force: bool = False):
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mashlab import Project
    from mashlab.tempo import precise_bpm_from_beats
    import numpy as np

    proj = Project.load(project)
    proj.ensure_dirs()
    files = proj.all_audio_files()
    if only:
        want = set(only.split(","))
        files = [f for f in files if f.stem.split("_", 1)[0] in want]

    todo = [
        f
        for f in files
        if force
        or not (proj.stems_dir / "roformer" / f.stem / "vocals.wav").exists()
        or not (proj.stems_dir / "htdemucs" / f.stem / "drums.wav").exists()
        or not (proj.beats_dir / f"{f.stem}.json").exists()
    ]
    print(f"[{project}] {len(todo)} of {len(files)} tracks to process on Modal L40S (BS-RoFormer overlap=4 + htdemucs_ft + Beat This!)", flush=True)
    if not todo:
        return

    t0 = time.perf_counter()
    print("Encoding lossless FLAC locally in parallel...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        encoded = list(ex.map(_wav_to_flac_bytes, todo))
    mb = sum(len(b) for _, b in encoded) / (1024 * 1024)
    print(f"Encoded {len(encoded)} tracks ({mb:.1f} MB lossless FLAC) in {time.perf_counter() - t0:.1f}s -> dispatching to Modal L40S fleet...", flush=True)

    tracks_arg = [t for t, _ in encoded]
    bytes_arg = [b for _, b in encoded]
    sep = StudioSeparator()

    done = 0
    with ThreadPoolExecutor(max_workers=6) as writer_ex:
        futures = []
        for res in sep.process_track.map(tracks_arg, bytes_arg, order_outputs=False):
            done += 1
            fut = writer_ex.submit(_write_result_locally, proj.root, res)
            futures.append((done, fut))
            print(f"  [GPU {done:>2}/{len(todo)}] received {res['track']} ({res['elapsed_s']:.1f}s GPU) — writing WAVs...", flush=True)
        for idx, fut in futures:
            msg = fut.result()
            print(f"  [OK  {idx:>2}/{len(todo)}] {msg}", flush=True)

    # Rebuild beats/summary.csv
    rows = []
    for f in proj.all_audio_files():
        p = proj.beats_dir / f"{f.stem}.json"
        if p.exists():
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
    if rows:
        pd.DataFrame(rows).to_csv(proj.beats_dir / "summary.csv", index=False)

    print(f"\nAll {len(todo)} tracks finished in {time.perf_counter() - t0:.1f}s total!", flush=True)
