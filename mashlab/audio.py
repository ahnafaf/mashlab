"""Fast audio I/O, Rubber Band rendering (with context padding & formant preservation),
batch rendering, STFT evaluation, and mastering/mixing chain.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfiltfilt, stft

from .project import Project

SR_ANALYSIS = 22050
SR_RENDER = 44100


def load_audio(path: Path | str, sr: int | None = None, mono: bool = True) -> tuple[np.ndarray, int]:
    """Fast WAV loader using soundfile + soxr (5-10x faster than librosa.load)."""
    y, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if mono and y.ndim == 2:
        y = y.mean(axis=1, dtype=np.float32)
    elif not mono and y.ndim == 1:
        y = np.stack([y, y], axis=1)
    if sr is not None and sr != orig_sr:
        if y.ndim == 1:
            y = soxr.resample(y, orig_sr, sr, quality="HQ").astype(np.float32)
        else:
            y = soxr.resample(y, orig_sr, sr, quality="HQ").astype(np.float32)
        orig_sr = sr
    return np.ascontiguousarray(y, dtype=np.float32), orig_sr


def audio_duration(path: Path | str) -> float:
    return float(sf.info(str(path)).duration)


def load_layer(
    project: Project,
    track: str,
    layer: str,
    sr: int = SR_ANALYSIS,
    mono: bool = True,
    include_drums: bool = False,
    prefer_stems: str = "consistent",
) -> np.ndarray:
    """Explicitly load a track layer without hidden sr-based side effects."""
    if layer == "vocals":
        p = project.vocal_stem_path(track, prefer=prefer_stems)
        y, _ = load_audio(p, sr=sr, mono=mono)
        return y
    if layer in ("inst", "instrumental"):
        paths = project.inst_stem_paths(track, include_drums=include_drums, prefer=prefer_stems)
        if not paths:
            raise FileNotFoundError(f"No instrumental stems found for {track}")
        acc = None
        for p in paths:
            part, _ = load_audio(p, sr=sr, mono=mono)
            if acc is None:
                acc = part
            else:
                n = min(len(acc), len(part))
                acc = acc[:n] + part[:n]
        return acc.astype(np.float32)
    if layer == "full":
        mw = project.mashup_wav()
        if mw and mw.stem == track:
            y, _ = load_audio(mw, sr=sr, mono=mono)
            return y
        p = project.sources_dir / f"{track}.wav"
        y, _ = load_audio(p, sr=sr, mono=mono)
        return y
    if layer in ("drums", "bass", "other"):
        p = project.stem_root("htdemucs") / track / f"{layer}.wav"
        y, _ = load_audio(p, sr=sr, mono=mono)
        return y
    raise ValueError(f"Unknown layer: {layer!r}")


def bandpass(y: np.ndarray, sr: int, lo_hz: float | None = None, hi_hz: float | None = None) -> np.ndarray:
    """Zero-phase Butterworth HP/LP/BP filter for carving vocal layers without mud."""
    if len(y) < 64:
        return y
    nyq = 0.5 * sr
    out = y
    if lo_hz and 20.0 < lo_hz < nyq * 0.95:
        sos = butter(3, lo_hz / nyq, btype="highpass", output="sos")
        out = sosfiltfilt(sos, out, axis=0).astype(np.float32)
    if hi_hz and 100.0 < hi_hz < nyq * 0.95:
        sos = butter(3, hi_hz / nyq, btype="lowpass", output="sos")
        out = sosfiltfilt(sos, out, axis=0).astype(np.float32)
    return out


def add_vocal_throw_echo(
    y: np.ndarray,
    sr: int,
    bpm: float = 126.0,
    wet: float = 0.32,
    delay_beats: float = 0.5,
) -> np.ndarray:
    """Tempo-synced filtered dub/pop vocal echo tail (lets phrases wash smoothly into the next singer)."""
    if wet <= 0.01 or len(y) < 512:
        return y
    delay_n = max(1, int(round((delay_beats * 60.0 / max(40.0, bpm)) * sr)))
    # Filter the echo signal warmly (450–3600 Hz) so echoes sit behind the next lead vocal
    filt = bandpass(y, sr, lo_hz=450.0, hi_hz=3600.0)
    tail_n = delay_n * 3
    if y.ndim == 2:
        out = np.zeros((len(y) + tail_n, 2), dtype=np.float32)
        out[: len(y)] = y
        # Ping-pong stereo taps!
        taps = [(1, wet, (1.0, 0.35)), (2, wet * 0.52, (0.35, 1.0)), (3, wet * 0.25, (0.85, 0.45))]
        for mult, gain, (gl, gr) in taps:
            off = mult * delay_n
            n = min(len(filt), len(out) - off)
            if n > 0:
                out[off : off + n, 0] += filt[:n, 0] * (gain * gl)
                out[off : off + n, 1] += filt[:n, 1] * (gain * gr)
        return out
    else:
        out = np.zeros(len(y) + tail_n, dtype=np.float32)
        out[: len(y)] = y
        for mult, gain in ((1, wet), (2, wet * 0.50), (3, wet * 0.22)):
            off = mult * delay_n
            n = min(len(filt), len(out) - off)
            if n > 0:
                out[off : off + n] += filt[:n] * gain
        return out


def apply_pan_stereo(y: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Equal-power stereo panner (-1.0 = full left, 0.0 = center, +1.0 = full right)."""
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * (np.pi / 4.0)
    gl, gr = float(np.cos(angle)), float(np.sin(angle))
    if y.ndim == 1:
        return np.stack([y * gl, y * gr], axis=1).astype(np.float32)
    # Balance stereo input while keeping mono compatibility
    mono = 0.5 * (y[:, 0] + y[:, 1])
    if abs(p) < 0.02:
        return y.astype(np.float32)
    return np.stack([y[:, 0] * gl + mono * (0.25 * gl), y[:, 1] * gr + mono * (0.25 * gr)], axis=1).astype(np.float32)


def _biquad_peaking(sr: int, f0: float, q: float, gain_db: float) -> np.ndarray:
    """Standard RBJ Audio EQ Cookbook peaking filter as an SOS section."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * q)
    cw = np.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_highshelf(sr: int, f0: float, q: float, gain_db: float) -> np.ndarray:
    """Standard RBJ Audio EQ Cookbook high-shelf filter as an SOS section."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    sq = 2.0 * np.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cw + sq)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw)
    b2 = A * ((A + 1.0) + (A - 1.0) * cw - sq)
    a0 = (A + 1.0) - (A - 1.0) * cw + sq
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw)
    a2 = (A + 1.0) - (A - 1.0) * cw - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def polish_vocals(y: np.ndarray, sr: int) -> np.ndarray:
    """Studio pop-vocal EQ polish: keeps chest warmth, cuts boxy throat mud (420 Hz),
    and adds crisp presence/air (+2.6 dB above 4.2 kHz) so vocals sound open & upfront.
    """
    if len(y) < 128 or not np.any(y):
        return y
    sos = np.vstack(
        [
            butter(2, 90.0 / (0.5 * sr), btype="highpass", output="sos"),
            _biquad_peaking(sr, 420.0, 1.2, -2.5),     # remove boxy/throaty mud
            _biquad_peaking(sr, 2800.0, 1.1, +1.5),    # vocal clarity & articulation
            _biquad_highshelf(sr, 5200.0, 0.7, +2.4),  # open studio air/shimmer
        ]
    )
    return sosfiltfilt(sos, y, axis=0).astype(np.float32)


def render_clip(
    y: np.ndarray,
    sr: int,
    src_time: float,
    dur_out: float,
    ratio: float,
    semis: float,
    *,
    context_s: float = 0.25,
    fade_s: float = 0.008,
    fade_in_s: float | None = None,
    fade_out_s: float | None = None,
    formant: bool = False,
    fine: bool = True,
    hp_hz: float | None = None,
    lp_hz: float | None = None,
    echo: float = 0.0,
    bpm: float = 126.0,
    pan: float = 0.0,
) -> np.ndarray:
    """Time-stretch and pitch-shift a clip with Rubber Band using context padding.

    Context padding ensures Rubber Band's phase vocoder never sees a cold start/end
    at the exact cut point, eliminating click/smear artifacts.
    Supports both mono (N,) and stereo (N, 2) arrays.
    """
    n_out = max(1, int(round(dur_out * sr)))
    is_stereo = y.ndim == 2
    shape_out = (n_out, y.shape[1]) if is_stereo else (n_out,)
    if dur_out <= 0.01 or ratio <= 0.1:
        return np.zeros(shape_out, dtype=np.float32)

    # Clamp negative src_time cleanly by inserting leading silence into the output
    lead_silence_out = 0.0
    if src_time < 0.0:
        lead_silence_out = -src_time / ratio
        if lead_silence_out >= dur_out:
            return np.zeros(shape_out, dtype=np.float32)
        src_time = 0.0

    eff_dur_out = dur_out - lead_silence_out
    need_src = eff_dur_out * ratio

    # Extract source with context margins on both sides
    pre_src = min(src_time, context_s * ratio)
    post_src = min(max(0.0, len(y) / sr - (src_time + need_src)), context_s * ratio)
    i0 = int(round((src_time - pre_src) * sr))
    i1 = min(len(y), int(round((src_time + need_src + post_src) * sr)))
    seg = y[i0:i1]

    if len(seg) < 512:
        return np.zeros(shape_out, dtype=np.float32)

    # Fast path: no meaningful stretch or pitch shift -> zero subprocess overhead!
    if abs(ratio - 1.0) < 1e-3 and abs(semis) < 0.02:
        trim0 = int(round(pre_src * sr))
        r = seg[trim0 : trim0 + int(round(eff_dur_out * sr))].copy()
    else:
        total_out_dur = len(seg) / (sr * ratio)
        cmd = ["rubberband", "-q"]
        if fine:
            cmd.append("--fine")
            cmd.append("--pitch-hq")
        # Avoid Rubber Band's cepstral --formant on small shifts (<=3 st): it adds hollow
        # "pinched throat" artifacts! Only enable --formant on extreme shifts (>=4 st).
        if formant and abs(semis) >= 4.0:
            cmd.append("--formant")
        cmd.extend(["-D", f"{total_out_dur:.5f}", "-p", f"{semis:.3f}"])
        with tempfile.TemporaryDirectory() as td:
            in_wav, out_wav = Path(td) / "i.wav", Path(td) / "o.wav"
            sf.write(str(in_wav), seg, sr, subtype="FLOAT")
            subprocess.run([*cmd, str(in_wav), str(out_wav)], check=True, stderr=subprocess.DEVNULL)
            r, _ = sf.read(str(out_wav), dtype="float32", always_2d=is_stereo)
        trim0 = int(round((pre_src / ratio) * sr))
        need_n = int(round(eff_dur_out * sr))
        r = r[trim0 : trim0 + need_n]

    # Assemble into exact output buffer with leading silence if src_time was < 0
    out = np.zeros(shape_out, dtype=np.float32)
    off = int(round(lead_silence_out * sr))
    take = min(len(r), n_out - off)
    if take > 0:
        out[off : off + take] = r[:take]

    # Asymmetric equal-power fade-in / fade-out (supports lush 0.2–1.5s crossfades!)
    fi_s = fade_s if fade_in_s is None else fade_in_s
    fo_s = fade_s if fade_out_s is None else fade_out_s
    fi = min(n_out // 2, int(round(max(0.0, fi_s) * sr)))
    fo = min(n_out // 2, int(round(max(0.0, fo_s) * sr)))
    if fi > 1:
        ramp_in = np.sin(np.linspace(0.0, np.pi * 0.5, fi, dtype=np.float32))
        if is_stereo:
            out[:fi] *= ramp_in[:, None]
        else:
            out[:fi] *= ramp_in
    if fo > 1:
        ramp_out = np.sin(np.linspace(np.pi * 0.5, 0.0, fo, dtype=np.float32))
        if is_stereo:
            out[-fo:] *= ramp_out[:, None]
        else:
            out[-fo:] *= ramp_out

    # Optional EQ carving (keeps stacked vocal layers crystal clear, zero mud!)
    if hp_hz or lp_hz:
        out = bandpass(out, sr, lo_hz=hp_hz, hi_hz=lp_hz)

    # Optional stereo panning (only when stereo output is requested)
    if is_stereo and abs(pan) > 0.01:
        out = apply_pan_stereo(out, pan=pan)

    # Optional tempo-synced vocal throw echo tail
    if echo > 0.01:
        out = add_vocal_throw_echo(out, sr, bpm=bpm, wet=echo, delay_beats=0.5)
    return out


def render_clips_parallel(jobs: Iterable[dict], max_workers: int | None = None) -> list[np.ndarray]:
    """Render a list of clip dicts in parallel using threads (rubberband is an external process)."""
    job_list = list(jobs)
    if not job_list:
        return []
    workers = max_workers or min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda j: render_clip(**j), job_list))


def stft_mag(y: np.ndarray, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Fast STFT magnitude via scipy.signal.stft (avoids librosa import/overhead)."""
    if y.ndim == 2:
        y = y.mean(axis=1)
    _, _, Z = stft(y, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros", padded=True)
    return np.abs(Z).astype(np.float32)


def spectral_fit(target: np.ndarray, candidate: np.ndarray, n_fft: int = 2048, hop: int = 512) -> tuple[float, float]:
    """Return (optimal_gain, explained_energy) on STFT magnitudes."""
    n = min(len(target), len(candidate))
    if n < 512 or not np.any(candidate[:n]):
        return 0.0, 0.0
    M = stft_mag(target[:n], n_fft=n_fft, hop=hop)
    R = stft_mag(candidate[:n], n_fft=n_fft, hop=hop)
    nf = min(M.shape[1], R.shape[1])
    M, R = M[:, :nf], R[:, :nf]
    denom = float(np.sum(R * R)) + 1e-9
    g = max(0.0, float(np.sum(M * R)) / denom)
    m_energy = float(np.sum(M * M)) + 1e-9
    ex = 1.0 - float(np.sum((M - g * R) ** 2)) / m_energy
    return g, ex


def rms_envelope(y: np.ndarray, sr: int, hop_s: float = 0.02, smooth_s: float = 0.12) -> np.ndarray:
    """Compute smooth per-sample RMS envelope for sidechain ducking."""
    mono = y.mean(axis=1) if y.ndim == 2 else y
    hop = max(1, int(round(hop_s * sr)))
    pad = (-len(mono)) % hop
    frames = np.pad(mono, (0, pad)).reshape(-1, hop)
    env = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    win = max(1, int(round(smooth_s / hop_s)))
    if win > 1:
        kernel = np.hanning(win * 2 + 1)
        kernel /= kernel.sum()
        env = np.convolve(env, kernel, mode="same")
    # Upsample smoothly back to sample rate
    x_old = np.linspace(0, len(mono) - 1, len(env))
    x_new = np.arange(len(mono))
    return np.interp(x_new, x_old, env).astype(np.float32)


def highpass(y: np.ndarray, sr: int, cutoff_hz: float = 110.0) -> np.ndarray:
    """Clean 4th-order zero-phase Butterworth high-pass filter (removes vocal mud/rumble)."""
    if len(y) < 64:
        return y
    sos = butter(4, cutoff_hz / (0.5 * sr), btype="highpass", output="sos")
    return sosfiltfilt(sos, y, axis=0).astype(np.float32)


def soft_limit(y: np.ndarray, ceiling: float = 0.94, drive_db: float = 0.0) -> np.ndarray:
    """Transparent soft-clipper / peak limiter so exports stay loud without harsh clipping."""
    x = y * float(10.0 ** (drive_db / 20.0))
    peak = float(np.max(np.abs(x))) + 1e-9
    if peak <= ceiling:
        return x.astype(np.float32)
    # Soft-knee tanh limiting above 0.75 * ceiling
    thresh = 0.75 * ceiling
    mag = np.abs(x)
    over = np.maximum(0.0, mag - thresh)
    headroom = ceiling - thresh
    limited = np.where(mag > thresh, thresh + headroom * np.tanh(over / headroom), mag)
    return (np.sign(x) * limited).astype(np.float32)


def mix_and_master(
    vocals: np.ndarray,
    inst: np.ndarray,
    sr: int = SR_RENDER,
    *,
    vocal_hp_hz: float = 110.0,
    duck_db: float = 2.5,
    vocal_balance_db: float = 1.0,
    target_rms: float = 0.16,
) -> np.ndarray:
    """Combine vocal and instrumental buses with high-pass vocal cleanup, gentle
    sidechain ducking of the instrumental under active vocals, and soft-limiting.
    """
    n = min(len(vocals), len(inst))
    v = vocals[:n].astype(np.float32, copy=True)
    b = inst[:n].astype(np.float32, copy=True)

    # Match channel count
    if v.ndim != b.ndim:
        if v.ndim == 1:
            v = np.stack([v, v], axis=1)
        else:
            b = np.stack([b, b], axis=1)

    if vocal_hp_hz > 0 and np.any(v):
        v = polish_vocals(v, sr)

    if vocal_balance_db != 0.0:
        v *= float(10.0 ** (vocal_balance_db / 20.0))

    # Sidechain duck instrumental gently whenever vocal energy is active
    if duck_db > 0.0 and np.any(v):
        env = rms_envelope(v, sr)
        ref = float(np.percentile(env[env > 1e-4], 75)) if np.any(env > 1e-4) else 1.0
        activity = np.clip(env / (ref + 1e-9), 0.0, 1.0)
        min_gain = float(10.0 ** (-duck_db / 20.0))
        duck_gain = 1.0 - (1.0 - min_gain) * activity
        if b.ndim == 2:
            b *= duck_gain[:, None]
        else:
            b *= duck_gain

    mix = v + b
    rms = float(np.sqrt(np.mean(mix * mix))) + 1e-9
    if rms > 1e-5:
        gain = min(target_rms / rms, 4.0)
        mix *= gain
    return soft_limit(mix, ceiling=0.95)
