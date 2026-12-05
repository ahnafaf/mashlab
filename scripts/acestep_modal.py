"""Modal L40S GPU Worker: ACE-Step 1.5 Surgical Transition Repainting & Mashup Gluing.

Architecture (preserves 100% bit-exact real 2026 artist vocals while using ACE-Step 1.5
as a musical transition arranger / glue engine on Modal L40S GPUs):

  1. Loads `ACE-Step/Ace-Step1.5` (`acestep-v15-turbo`) onto an L40S (48 GB VRAM),
     caching checkpoints permanently in a Modal Volume (`mashlab-acestep-v15`).
  2. For every section boundary in `acestep_seams.json`, extracts a ~26-second
     context window centered on the seam (hearing ~10s of the outgoing section AND
     ~10s of the incoming section!) and runs `task_type="repaint"` with
     `chunk_mask_mode="explicit"`, `bpm=122`, `keyscale="D major"`, `thinking=False`.
  3. Crossfades ONLY the newly repainted seam window back into the bit-exact original
     audio with RMS loudness matching and equal-power Hann crossfades -> ZERO VAE
     degradation on the real 2026 hooks!
  4. Runs BOTH:
       - Instrumental Bed Seam Repainting (musical drum fills, bass glides, chord bridges)
       - Full-Mix Vocal-Safe Seam Repainting (vocal-chop swells / risers in vocal-free gaps)
     Then remasters our polished 2026 vocals over the GPU-glued bed and exports
     `export_master_acestep_*.wav` + `export_inst_acestep_*.wav`!

Usage:
  .venv/bin/python -m modal run scripts/acestep_modal.py --project 2026
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import modal

APP_NAME = "mashlab-acestep-15-glue"
VOLUME_NAME = "mashlab-acestep-v15"
CHECKPOINT_DIR = "/checkpoints"

acestep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1", "sox", "curl")
    .pip_install("uv", "huggingface_hub>=0.28.0", "soundfile", "scipy", "numpy")
    .run_commands(
        "git clone --depth 1 https://github.com/ACE-Step/ACE-Step-1.5.git /opt/acestep",
        "uv pip install --system --no-cache -e /opt/acestep",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTHONUNBUFFERED": "1"})
)

app = modal.App(APP_NAME)
ckpt_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _ensure_checkpoints() -> str:
    """Download ACE-Step 1.5 checkpoints into the persistent Modal volume once."""
    from pathlib import Path
    from huggingface_hub import snapshot_download

    root = Path(CHECKPOINT_DIR)
    root.mkdir(parents=True, exist_ok=True)
    # Symlink /opt/acestep/checkpoints -> /checkpoints so AceStepHandler finds them cleanly
    link = Path("/opt/acestep/checkpoints")
    if link.exists() and not link.is_symlink():
        import shutil
        shutil.rmtree(link)
    if not link.is_symlink():
        link.symlink_to(root)

    turbo_dir = root / "acestep-v15-turbo"
    vae_dir = root / "vae"
    if not (turbo_dir.exists() and any(turbo_dir.iterdir())) or not (vae_dir.exists() and any(vae_dir.iterdir())):
        print("[ACE-Step] Downloading ACE-Step/Ace-Step1.5 weights to persistent Modal volume...", flush=True)
        t0 = time.perf_counter()
        snapshot_download(
            repo_id="ACE-Step/Ace-Step1.5",
            local_dir=str(root),
            # Skip huge 1.7B/4B LM weights since repaint runs with thinking=False (DiT + VAE + text encoder only!)
            ignore_patterns=["acestep-5Hz-lm-4B/*", "acestep-5Hz-lm-1.7B/*", "*.md"],
        )
        ckpt_vol.commit()
        print(f"[ACE-Step] Weights cached in {time.perf_counter() - t0:.1f}s!", flush=True)
    else:
        print("[ACE-Step] Using cached weights from Modal volume.", flush=True)
    return str(root)


@app.function(
    image=acestep_image,
    gpu="L40S",
    volumes={CHECKPOINT_DIR: ckpt_vol},
    timeout=900,
)
def repaint_seams_gpu(
    inst_wav_bytes: bytes,
    master_wav_bytes: bytes,
    seams_cfg: dict,
    seed: int = 2026,
) -> dict:
    """Repaint all transition seams on GPU using ACE-Step 1.5 (`acestep-v15-turbo`)."""
    import inspect
    import numpy as np
    import soundfile as sf

    t_start = time.perf_counter()
    _ensure_checkpoints()

    sys.path.insert(0, "/opt/acestep")
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    print("[ACE-Step] Initializing AceStepHandler (acestep-v15-turbo) on L40S...", flush=True)
    dit_handler = AceStepHandler()
    init_sig = inspect.signature(dit_handler.initialize_service)
    init_kwargs = {
        "project_root": "/opt/acestep",
        "config_path": "acestep-v15-turbo",
        "device": "cuda",
    }
    if "offload_to_cpu" in init_sig.parameters:
        init_kwargs["offload_to_cpu"] = False
    status, ok = dit_handler.initialize_service(**init_kwargs)
    print(f"[ACE-Step] Handler ready ({ok}): {status}", flush=True)

    # Check supported GenerationParams fields cleanly so we never fail on minor repo version diffs
    gp_fields = set(inspect.signature(GenerationParams).parameters.keys())
    gc_fields = set(inspect.signature(GenerationConfig).parameters.keys())
    print(f"[ACE-Step] GenerationParams fields: {sorted(gp_fields)}", flush=True)

    inst_y, sr = sf.read(io.BytesIO(inst_wav_bytes), dtype="float32", always_2d=True)
    mast_y, sr_m = sf.read(io.BytesIO(master_wav_bytes), dtype="float32", always_2d=True)
    assert sr == sr_m, f"Sample rate mismatch: {sr} vs {sr_m}"
    dur_total = len(inst_y) / sr
    bpm = int(round(float(seams_cfg.get("bpm", 122.0))))
    key_str = str(seams_cfg.get("key", "D major"))
    seams = seams_cfg.get("seams", [])

    def _run_repaint_window(
        full_audio: np.ndarray,
        seam_s: float,
        seam_e: float,
        caption: str,
        lyrics: str,
        run_seed: int,
        tag: str,
    ) -> np.ndarray | None:
        """Extract ~26s centered context window, run ACE-Step repaint on [seam_s, seam_e],
        and return the repainted slice matched to the exact length of [seam_s, seam_e] (+margins).
        """
        ctx_pad = 10.0
        win_s = max(0.0, seam_s - ctx_pad)
        win_e = min(dur_total, seam_e + ctx_pad)
        i0, i1 = int(round(win_s * sr)), int(round(win_e * sr))
        win_audio = full_audio[i0:i1]
        local_s = max(0.25, seam_s - win_s)
        local_e = min((len(win_audio) / sr) - 0.25, seam_e - win_s)

        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "src.wav"
            out_dir = Path(td) / "out"
            out_dir.mkdir(exist_ok=True)
            sf.write(str(in_path), win_audio, sr, subtype="PCM_16")

            p_kw = {
                "task_type": "repaint",
                "src_audio": str(in_path),
                "repainting_start": round(local_s, 3),
                "repainting_end": round(local_e, 3),
                "caption": caption,
                "lyrics": lyrics,
                "bpm": bpm,
                "keyscale": key_str,
                "timesignature": "4",
                "duration": round(len(win_audio) / sr, 2),
                "inference_steps": 8,
                "thinking": False,
                "seed": run_seed,
            }
            if "chunk_mask_mode" in gp_fields:
                p_kw["chunk_mask_mode"] = "explicit"
            if "repaint_latent_crossfade_frames" in gp_fields:
                p_kw["repaint_latent_crossfade_frames"] = 6
            # Filter strictly to supported dataclass fields
            p_kw = {k: v for k, v in p_kw.items() if k in gp_fields}

            c_kw = {
                "batch_size": 1,
                "audio_format": "wav",
                "use_random_seed": False,
                "seeds": [run_seed],
            }
            c_kw = {k: v for k, v in c_kw.items() if k in gc_fields}

            t0 = time.perf_counter()
            res = generate_music(
                dit_handler,
                None,
                GenerationParams(**p_kw),
                GenerationConfig(**c_kw),
                save_dir=str(out_dir),
            )
            if not getattr(res, "success", False) or not getattr(res, "audios", None):
                print(f"[ACE-Step] WARN {tag} failed: {getattr(res, 'error', 'unknown')}", flush=True)
                return None

            a0 = res.audios[0]
            if a0.get("path") and Path(a0["path"]).exists():
                gen_y, gen_sr = sf.read(a0["path"], dtype="float32", always_2d=True)
            elif a0.get("tensor") is not None:
                ten = a0["tensor"].detach().cpu().float().numpy()
                gen_y = ten.T if ten.ndim == 2 and ten.shape[0] <= 2 else ten
                gen_sr = int(a0.get("sample_rate", 48000))
            else:
                return None

            # Resample back to sr (44100 Hz) if ACE-Step outputs 48000 Hz
            if gen_sr != sr:
                from math import gcd
                from scipy.signal import resample_poly
                g = gcd(sr, gen_sr)
                gen_y = resample_poly(gen_y, sr // g, gen_sr // g, axis=0).astype(np.float32)

            print(
                f"[ACE-Step] {tag} repainted [{seam_s:.2f}s -> {seam_e:.2f}s] "
                f"(local {local_s:.2f}->{local_e:.2f}s in {len(win_audio)/sr:.1f}s ctx) in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            return (win_s, gen_y)

    def _splice_repainted(
        base: np.ndarray,
        win_s: float,
        gen_y: np.ndarray,
        seam_s: float,
        seam_e: float,
        xfade_s: float = 0.22,
    ) -> np.ndarray:
        """Splice ONLY [seam_s - xfade, seam_e + xfade] from gen_y into base with RMS matching
        and equal-power Hann crossfades, keeping all surrounding audio 100% bit-exact!
        """
        out = base.copy()
        a_s = max(win_s, seam_s - xfade_s)
        a_e = min(win_s + len(gen_y) / sr, seam_e + xfade_s)
        if a_e <= a_s + 0.3:
            return out

        g0 = int(round((a_s - win_s) * sr))
        b0 = int(round(a_s * sr))
        n_seg = min(int(round((a_e - a_s) * sr)), len(gen_y) - g0, len(out) - b0)
        if n_seg <= 512:
            return out

        patch = gen_y[g0 : g0 + n_seg].copy()
        orig = out[b0 : b0 + n_seg]

        # Match RMS loudness of the AI patch smoothly to the surrounding original stem
        ref_pre = out[max(0, b0 - int(2.0 * sr)) : b0]
        ref_post = out[b0 + n_seg : min(len(out), b0 + n_seg + int(2.0 * sr))]
        ref_rms = float(np.sqrt(np.mean(np.concatenate([ref_pre, ref_post]) ** 2) + 1e-10))
        pat_rms = float(np.sqrt(np.mean(patch ** 2) + 1e-10))
        if pat_rms > 1e-4 and ref_rms > 1e-4:
            gain = float(np.clip(ref_rms / pat_rms, 0.45, 1.85))
            patch *= gain

        xf = min(n_seg // 3, int(round(xfade_s * sr)))
        mask = np.ones(n_seg, dtype=np.float32)
        if xf > 1:
            t_in = np.linspace(0.0, np.pi * 0.5, xf, dtype=np.float32)
            mask[:xf] = np.sin(t_in) ** 2
            mask[-xf:] = np.cos(t_in) ** 2

        out[b0 : b0 + n_seg] = orig * (1.0 - mask[:, None]) + patch * mask[:, None]
        return out

    glued_inst = inst_y.copy()
    glued_master = mast_y.copy()
    report = []

    for sm in seams:
        idx = sm["index"]
        s0, s1 = float(sm["seam_start"]), float(sm["seam_end"])
        cap = str(sm["caption"])

        # 1. Always repaint the instrumental bed transition seam (musical drum fill, bass glide, chord bridge!)
        res_inst = _run_repaint_window(
            glued_inst,
            s0,
            s1,
            caption=cap,
            lyrics="[Instrumental]",
            run_seed=seed + idx * 17,
            tag=f"INST seam #{idx} ({sm['from_section'][:14]} -> {sm['to_section'][:14]})",
        )
        ok_inst = False
        if res_inst is not None:
            ws, gy = res_inst
            glued_inst = _splice_repainted(glued_inst, ws, gy, s0, s1, xfade_s=0.25)
            ok_inst = True

        # 2. If the seam window is vocal-free, ALSO repaint the full-mix transition pocket
        #    so ACE-Step weaves vocal reverb tails / airy harmonies / risers directly across the gap!
        ok_mix = False
        if sm.get("vocal_safe", False) and (s1 - s0) >= 1.2:
            mix_cap = (
                f"seamless modern radio pop megamix transition bridge from {sm['from_section']} into {sm['to_section']}, "
                f"122 BPM D major, lush vocal reverb wash, pitched vocal chop riser, crisp snare fill and impact drop"
            )
            res_mix = _run_repaint_window(
                glued_master,
                s0,
                s1,
                caption=mix_cap,
                lyrics="[Instrumental]",
                run_seed=seed + 100 + idx * 17,
                tag=f"MIX  seam #{idx} ({sm['from_section'][:14]} -> {sm['to_section'][:14]})",
            )
            if res_mix is not None:
                ws, gy = res_mix
                glued_master = _splice_repainted(glued_master, ws, gy, s0, s1, xfade_s=0.20)
                ok_mix = True

        report.append(
            {
                "index": idx,
                "from": sm["from_section"],
                "to": sm["to_section"],
                "seam_start": s0,
                "seam_end": s1,
                "inst_repainted": ok_inst,
                "mix_repainted": ok_mix,
            }
        )

    def _to_wav_bytes(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        sf.write(buf, np.clip(arr, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    elapsed = time.perf_counter() - t_start
    print(f"[ACE-Step] All {len(seams)} transitions completed in {elapsed:.1f}s!", flush=True)
    return {
        "inst_glued_wav": _to_wav_bytes(glued_inst),
        "master_seam_glued_wav": _to_wav_bytes(glued_master),
        "report": report,
        "elapsed_s": round(elapsed, 1),
    }


@app.local_entrypoint()
def main(project: str = "2026", seed: int = 2026):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import soundfile as sf
    import numpy as np
    from mashlab import Project
    from mashlab.audio import SR_RENDER, mix_and_master

    proj = Project.load(project)
    ed = proj.editor_dir
    seams_path = ed / "acestep_seams.json"
    if not seams_path.exists():
        raise SystemExit(f"Missing {seams_path} — run scripts/compose_2026.py first!")

    seams_cfg = json.loads(seams_path.read_text(encoding="utf-8"))
    # Grab latest exported stems
    inst_files = sorted(ed.glob("export_inst_*.wav"))
    voc_files = sorted(ed.glob("export_vocals_*.wav"))
    mast_files = sorted(ed.glob("export_master_*.wav"))
    # Exclude previously generated acestep files when selecting raw stems
    inst_files = [p for p in inst_files if "acestep" not in p.name]
    voc_files = [p for p in voc_files if "acestep" not in p.name]
    mast_files = [p for p in mast_files if "acestep" not in p.name]
    if not inst_files or not voc_files or not mast_files:
        raise SystemExit("No exported stems found — run scripts/compose_2026.py first!")

    p_inst = inst_files[-1]
    p_voc = voc_files[-1]
    p_mast = mast_files[-1]
    print(f"Sending stems to Modal L40S (ACE-Step 1.5):")
    print(f"  inst  : {p_inst.name}")
    print(f"  vocals: {p_voc.name}")
    print(f"  master: {p_mast.name}")
    print(f"  seams : {len(seams_cfg['seams'])} section transitions @ {seams_cfg['bpm']} BPM / {seams_cfg['key']}")

    res = repaint_seams_gpu.remote(
        p_inst.read_bytes(),
        p_mast.read_bytes(),
        seams_cfg,
        seed=seed,
    )

    stamp = time.strftime("%H%M%S")
    out_inst = ed / f"export_inst_acestep_{stamp}.wav"
    out_seam_mix = ed / f"export_master_acestep_seams_{stamp}.wav"
    out_hybrid = ed / f"export_master_acestep_hybrid_{stamp}.wav"

    out_inst.write_bytes(res["inst_glued_wav"])
    out_seam_mix.write_bytes(res["master_seam_glued_wav"])

    # Also build the pristine Hybrid Master:
    # Real polished 2026 artist vocals + ACE-Step GPU-glued instrumental bed (with sidechain ducking & soft limit)!
    voc_y, sr_v = sf.read(str(p_voc), dtype="float32", always_2d=True)
    glued_inst_y, sr_i = sf.read(str(out_inst), dtype="float32", always_2d=True)
    # Match vocal/inst gain balance to raw stems before mix_and_master
    hybrid = mix_and_master(voc_y, glued_inst_y, sr=SR_RENDER, vocal_hp_hz=0.0, duck_db=2.8, vocal_balance_db=0.8)
    sf.write(str(out_hybrid), hybrid, SR_RENDER, subtype="PCM_16")

    print(f"\n=== ACE-Step 1.5 GPU Glue Complete ({res['elapsed_s']}s on Modal L40S) ===")
    for r in res["report"]:
        print(
            f"  #{r['index']}  {r['seam_start']:6.2f}-{r['seam_end']:6.2f}s  "
            f"inst={'OK' if r['inst_repainted'] else 'skip'}  mix={'OK' if r['mix_repainted'] else 'skip'}  "
            f"({r['from']} -> {r['to']})"
        )
    print("\nSaved files:")
    print(f"  1. Hybrid Master (100% real vocals + ACE-Step glued bed) : {out_hybrid}")
    print(f"  2. Full-Mix Seam-Glued Master (ACE-Step bridge swells)   : {out_seam_mix}")
    print(f"  3. ACE-Step Glued Instrumental Bed                       : {out_inst}")
