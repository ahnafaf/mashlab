"""Generate formal white-background publication-grade figures (300 DPI) for PAPER.pdf.

Outputs (saved to figures/):
  1. figures/fig1_tempo_dead_zone.png       : Tempo distribution (4x dead zone) & stretch floor curve
  2. figures/fig2_spectral_and_duration.png : Spectral centroid shift (-415 Hz) & duration compression (-48s)
  3. figures/fig3_key_vs_timbre_paradox.png : Key transposition curves & 2026 vocal MFCC PCA map
  4. figures/fig4_gpu_and_seams.png         : 12x L40S GPU search results & ACE-Step 1.5 seam timeline
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mashlab import Project
from mashlab.audio import load_layer
from mashlab.tempo import NOTES, best_semitone_shift, best_tempo_ratio, parse_key

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_JSON = Path("/tmp/mashlab_paper_acoustic_cache.json")

# Clean white-background academic journal palette (Nature / ISMIR / NeurIPS style)
BG = "#ffffff"
PANEL = "#ffffff"
GRID = "#e5e7eb"
SPINE = "#374151"
TEXT = "#111827"
DIM = "#4b5563"
C2009 = "#1d4ed8"   # deep academic blue
C2026 = "#be123c"   # academic crimson
WARN = "#b45309"    # warm ochre/amber
VIOLET = "#6d28d9"  # deep violet
GREEN = "#047857"   # forest emerald

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": DIM,
    "ytick.color": DIM,
    "text.color": TEXT,
    "grid.color": GRID,
    "grid.alpha": 0.9,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Georgia", "DejaVu Serif"],
    "font.size": 10.0,
})


def load_cohort(name: str):
    fpath = Path("analysis/features.csv") if name == "2009" else Path("projects/2026/analysis/features.csv")
    df = pd.read_csv(fpath)
    if "track" not in df.columns and "file" in df.columns:
        df["track"] = df["file"].str.replace(r"\.wav$", "", regex=True)
    return df[~df["track"].str.startswith("00_")].reset_index(drop=True)


def fig1_tempo_dead_zone(df09: pd.DataFrame, df26: pd.DataFrame):
    b09 = df09["bpm"].astype(float).values
    b26 = df26["bpm"].astype(float).values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300)
    fig.subplots_adjust(wspace=0.26, top=0.86, bottom=0.16, left=0.06, right=0.98)

    # Panel A: Native tempo distribution + dead zone
    bins = np.arange(65, 176, 8)
    ax1.axvspan(92, 115, color="#fef3c7", alpha=0.85, zorder=0)
    ax1.axvline(92, color=WARN, ls="--", lw=1.0, alpha=0.85)
    ax1.axvline(115, color=WARN, ls="--", lw=1.0, alpha=0.85)
    ax1.hist(b09, bins=bins, alpha=0.52, color=C2009, edgecolor="#ffffff", lw=0.8, label="2009 Top 25 (Bimodal)")
    ax1.hist(b26, bins=bins, alpha=0.55, color=C2026, edgecolor="#ffffff", lw=0.8, label="2026 Top 25 (Dead-Zone Crowded)")
    ax1.scatter(b09, np.full_like(b09, -0.32), color=C2009, s=22, alpha=0.95, marker="|")
    ax1.scatter(b26, np.full_like(b26, -0.68), color=C2026, s=22, alpha=0.95, marker="|")
    ax1.text(103.5, 5.75, "Tempo Dead Zone\n(92 to 115 BPM)\n2009: 2/25 (8%)\n2026: 8/25 (32%)",
             ha="center", va="top", fontsize=8.4, fontweight="bold", color=WARN,
             bbox=dict(boxstyle="round,pad=0.32", fc="#fffbeb", ec=WARN, lw=0.9))
    ax1.set_title("(a) Native Tempo Distribution (N = 25 per cohort)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Native Song Tempo (BPM)")
    ax1.set_ylabel("Number of Songs")
    ax1.set_ylim(-0.95, 6.2)
    ax1.grid(True, axis="y", ls=":")
    ax1.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="#ffffff", edgecolor=GRID)

    # Panel B: Octave-folded time-stretch floor
    grid_bpm = np.linspace(92, 142, 150)
    s09 = [np.mean([abs(best_tempo_ratio(b, m) - 1.0) * 100.0 for b in b09]) for m in grid_bpm]
    s26 = [np.mean([abs(best_tempo_ratio(b, m) - 1.0) * 100.0 for b in b26]) for m in grid_bpm]
    i09, i26 = int(np.argmin(s09)), int(np.argmin(s26))

    ax2.plot(grid_bpm, s09, color=C2009, lw=2.3, label=f"2009 Mean Stretch (min {s09[i09]:.2f}% at {grid_bpm[i09]:.0f} BPM)")
    ax2.plot(grid_bpm, s26, color=C2026, lw=2.3, label=f"2026 Mean Stretch (min {s26[i26]:.2f}% at {grid_bpm[i26]:.0f} BPM)")
    ax2.fill_between(grid_bpm, s09, s26, where=(np.array(s26) > np.array(s09)), color=C2026, alpha=0.10)
    ax2.scatter([grid_bpm[i09]], [s09[i09]], color=C2009, s=55, zorder=5, edgecolor="#ffffff", lw=1.0)
    ax2.scatter([grid_bpm[i26]], [s26[i26]], color=C2026, s=55, zorder=5, edgecolor="#ffffff", lw=1.0)
    ax2.annotate(f"2009 min: {s09[i09]:.2f}%\n(Earworm used 130 BPM)",
                 xy=(grid_bpm[i09], s09[i09]), xytext=(116, 10.3),
                 arrowprops=dict(arrowstyle="->", color=C2009, lw=1.1), fontsize=8.4, color=C2009, fontweight="bold")
    ax2.annotate(f"2026 min: {s26[i26]:.2f}%\n(+22.4% higher floor)",
                 xy=(grid_bpm[i26], s26[i26]), xytext=(94, 19.3),
                 arrowprops=dict(arrowstyle="->", color=C2026, lw=1.1), fontsize=8.4, color=C2026, fontweight="bold")
    ax2.set_title("(b) Minimum Octave-Folded Time-Stretch vs. Master BPM", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Candidate Master Tempo (BPM)")
    ax2.set_ylabel("Mean Required Time-Stretch (%)")
    ax2.set_ylim(9.5, 22.8)
    ax2.grid(True, ls=":")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="#ffffff", edgecolor=GRID)

    fig.savefig(OUT_DIR / "fig1_tempo_dead_zone.png", facecolor=BG)
    plt.close(fig)
    print("Saved fig1_tempo_dead_zone.png", flush=True)


def extract_spectral_and_mfcc():
    if CACHE_JSON.exists():
        raw = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
        for k in raw:
            for r in raw[k]:
                r["mfcc"] = np.asarray(r["mfcc"], dtype=np.float32)
        return raw

    out = {}
    for pname in ("2009", "2026"):
        proj = Project.load(pname)
        rows = []
        for tr in proj.source_tracks():
            try:
                yv = load_layer(proj, tr, "vocals", sr=22050, mono=True, prefer_stems="best")
                yi = load_layer(proj, tr, "inst", sr=22050, mono=True, include_drums=True, prefer_stems="htdemucs")
            except Exception:
                continue
            mid = len(yv) // 2
            sl = slice(max(0, mid - 30 * 22050), min(len(yv), mid + 30 * 22050))
            sv, si = yv[sl], yi[sl]
            vc = float(librosa.feature.spectral_centroid(y=sv, sr=22050).mean())
            ic = float(librosa.feature.spectral_centroid(y=si, sr=22050).mean())
            mv = librosa.feature.mfcc(y=sv, sr=22050, n_mfcc=20)[1:].mean(axis=1)
            mv = (mv / (np.linalg.norm(mv) + 1e-8)).tolist()
            rows.append({"track": tr, "dur": len(yv) / 22050.0, "v_cent": vc, "i_cent": ic, "mfcc": mv})
        out[pname] = rows
    CACHE_JSON.write_text(json.dumps(out), encoding="utf-8")
    for k in out:
        for r in out[k]:
            r["mfcc"] = np.asarray(r["mfcc"], dtype=np.float32)
    return out


def fig2_spectral_and_duration(ac: dict):
    r09, r26 = ac["2009"], ac["2026"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300)
    fig.subplots_adjust(wspace=0.26, top=0.86, bottom=0.16, left=0.07, right=0.98)

    ic09, vc09 = [x["i_cent"] for x in r09], [x["v_cent"] for x in r09]
    ic26, vc26 = [x["i_cent"] for x in r26], [x["v_cent"] for x in r26]
    ax1.axvspan(700, 1750, color="#fff1f2", alpha=0.85, zorder=0)
    ax1.scatter(ic09, vc09, color=C2009, s=46, alpha=0.78, edgecolor="#ffffff", lw=0.6, label="2009 Tracks")
    ax1.scatter(ic26, vc26, color=C2026, s=46, alpha=0.82, edgecolor="#ffffff", lw=0.6, label="2026 Tracks")
    m09 = (np.mean(ic09), np.mean(vc09))
    m26 = (np.mean(ic26), np.mean(vc26))
    ax1.scatter([m09[0]], [m09[1]], color=C2009, s=170, marker="*", edgecolor="#111827", lw=0.9, zorder=6)
    ax1.scatter([m26[0]], [m26[1]], color=C2026, s=170, marker="*", edgecolor="#111827", lw=0.9, zorder=6)
    ax1.annotate("", xy=m26, xytext=m09, arrowprops=dict(arrowstyle="->,head_width=0.35", color=WARN, lw=2.2))
    ax1.text((m09[0] + m26[0]) / 2 - 200, (m09[1] + m26[1]) / 2 + 230,
             f"-{m09[0]-m26[0]:.0f} Hz inst\n-{m09[1]-m26[1]:.0f} Hz vocal",
             fontsize=8.5, fontweight="bold", color=WARN,
             bbox=dict(boxstyle="round,pad=0.28", fc="#fffbeb", ec=WARN, lw=0.9))
    ax1.text(780, 3680, "Dark low-mid region\n(vocal mud risk)", fontsize=8.2, color=DIM, style="italic")
    ax1.set_title("(a) Instrumental vs. Vocal Spectral Centroid", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Instrumental Spectral Centroid (Hz)")
    ax1.set_ylabel("Vocal Spectral Centroid (Hz)")
    ax1.set_xlim(700, 3250)
    ax1.set_ylim(1750, 3950)
    ax1.grid(True, ls=":")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="#ffffff", edgecolor=GRID)

    # Panel B: Song durations
    d09 = [x["dur"] for x in r09]
    d26 = [x["dur"] for x in r26]
    bp = ax2.boxplot([d09, d26], positions=[1, 2], widths=0.40, patch_artist=True,
                     showfliers=False, medianprops=dict(color="#111827", lw=2.0),
                     whiskerprops=dict(color=DIM, lw=1.2), capprops=dict(color=DIM, lw=1.2))
    bp["boxes"][0].set(facecolor="#dbeafe", edgecolor=C2009, lw=1.5)
    bp["boxes"][1].set(facecolor="#ffe4e6", edgecolor=C2026, lw=1.5)
    rng = np.random.default_rng(42)
    ax2.scatter(1 + rng.uniform(-0.13, 0.13, len(d09)), d09, color=C2009, s=36, alpha=0.88, edgecolor="#ffffff", lw=0.5, zorder=4)
    ax2.scatter(2 + rng.uniform(-0.13, 0.13, len(d26)), d26, color=C2026, s=36, alpha=0.88, edgecolor="#ffffff", lw=0.5, zorder=4)

    ax2.text(1.0, 344, f"Mean: {np.mean(d09):.1f}s (4:04)", ha="center", fontsize=8.8, fontweight="bold", color=C2009)
    ax2.text(2.0, 278, f"Mean: {np.mean(d26):.1f}s (3:16)\n-47.8s (-19.6%)", ha="center", fontsize=8.8, fontweight="bold", color=C2026,
             bbox=dict(boxstyle="round,pad=0.28", fc="#fff1f2", ec=C2026, lw=0.9))
    ax2.annotate("Babydoll (1:39)", xy=(2.0, 99.5), xytext=(1.36, 102),
                 arrowprops=dict(arrowstyle="->", color=DIM, lw=0.9), fontsize=8.2, color=DIM)
    ax2.annotate("Janice STFU (2:15)", xy=(2.0, 135.0), xytext=(1.26, 136),
                 arrowprops=dict(arrowstyle="->", color=DIM, lw=0.9), fontsize=8.2, color=DIM)
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(["2009 Top 25\n(Pre-Streaming Era)", "2026 Top 25\n(Streaming Era)"], fontsize=9.5)
    ax2.set_ylabel("Track Duration (seconds)")
    ax2.set_title("(b) Track Duration Compression", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_ylim(80, 365)
    ax2.grid(True, axis="y", ls=":")

    fig.savefig(OUT_DIR / "fig2_spectral_and_duration.png", facecolor=BG)
    plt.close(fig)
    print("Saved fig2_spectral_and_duration.png", flush=True)


def fig3_key_vs_timbre_paradox(df09: pd.DataFrame, df26: pd.DataFrame, ac: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    fig.subplots_adjust(wspace=0.26, top=0.86, bottom=0.17, left=0.06, right=0.98)

    sh09, sh26 = [], []
    for n in NOTES:
        tt, tm = parse_key(f"{n} major")
        sh09.append(np.mean([abs(best_semitone_shift(*parse_key(k), tt, tm)) for k in df09["key"]]))
        sh26.append(np.mean([abs(best_semitone_shift(*parse_key(k), tt, tm)) for k in df26["key"]]))
    x = np.arange(len(NOTES))
    ax1.plot(x, sh09, "-o", color=C2009, lw=2.1, ms=5.5, label=f"2009 Mean |Shift| (min {min(sh09):.2f} st)")
    ax1.plot(x, sh26, "-o", color=C2026, lw=2.1, ms=5.5, label=f"2026 Mean |Shift| (min {min(sh26):.2f} st)")
    d_idx = NOTES.index("D")
    ax1.scatter([d_idx], [sh26[d_idx]], color=GREEN, s=100, zorder=6, edgecolor="#ffffff", lw=1.0)
    ax1.annotate("Selected Master: D major\n(17/25 tracks within 2 st)",
                 xy=(d_idx, sh26[d_idx]), xytext=(d_idx + 1.1, 2.02),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2), fontsize=8.4, color=GREEN, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{n} maj" for n in NOTES], rotation=35, ha="right", fontsize=8.5)
    ax1.set_ylabel("Mean |Semitone Shift| (25 Tracks)")
    ax1.set_title("(a) Key Transposition Cost Across Pitch Classes", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_ylim(1.9, 3.95)
    ax1.grid(True, ls=":")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="#ffffff", edgecolor=GRID)

    # Panel B: 2026 Vocal MFCC PCA
    rows = ac["2026"]
    X = np.vstack([r["mfcc"] for r in rows])
    Xc = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ vt[:2].T

    vibe_groups = {
        "Country / Acoustic": ({"01_", "06_", "15_", "16_", "22_"}, WARN),
        "Soul / Warm Pop (Verse 1)": ({"02_", "03_", "04_", "12_", "13_"}, GREEN),
        "Sleek / Dark Pop": ({"05_", "07_", "09_", "11_", "14_", "17_", "19_"}, C2009),
        "Heartbreak Alt-Pop / R&B": ({"08_", "10_", "18_", "20_", "21_", "23_", "24_", "25_"}, C2026),
    }
    short_names = {
        "01_": "Choosin' Texas", "02_": "Man I Need", "03_": "So Easy", "04_": "I Just Might",
        "05_": "Dracula", "08_": "Ordinary", "09_": "Ophelia", "12_": "Risk It All",
        "13_": "Boston", "16_": "Can't Love You", "20_": "Back to Friends", "21_": "Hate That I Made",
    }
    coords = {}
    for idx, r in enumerate(rows):
        pref = r["track"][:3]
        coords[pref] = (Z[idx, 0], Z[idx, 1])
        col = DIM
        for _, (pset, gcol) in vibe_groups.items():
            if pref in pset:
                col = gcol
                break
        ax2.scatter(Z[idx, 0], Z[idx, 1], color=col, s=58, alpha=0.88, edgecolor="#ffffff", lw=0.7, zorder=4)
        if pref in short_names:
            dx, dy = (0.015, 0.014)
            if pref == "05_": dx, dy = (-0.095, -0.045)
            if pref == "01_": dx, dy = (0.015, -0.032)
            if pref == "02_": dx, dy = (0.022, 0.018)
            if pref == "09_": dx, dy = (-0.092, 0.024)
            if pref == "03_": dx, dy = (0.015, -0.024)
            ax2.text(Z[idx, 0] + dx, Z[idx, 1] + dy, short_names[pref], fontsize=7.8, color=TEXT)

    if "01_" in coords and "05_" in coords:
        p1, p5 = coords["01_"], coords["05_"]
        ax2.plot([p1[0], p5[0]], [p1[1], p5[1]], ls="--", color="#dc2626", lw=1.3, alpha=0.85, zorder=3)
        ax2.text((p1[0] + p5[0]) / 2 - 0.125, (p1[1] + p5[1]) / 2 + 0.01,
                 "Close in MFCC,\nclashes by ear", fontsize=7.8, color="#dc2626", fontweight="bold", ha="center")

    handles = [mpatches.Patch(color=c, label=n) for n, (_, c) in vibe_groups.items()]
    ax2.legend(handles=handles, loc="lower right", fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor=GRID)
    ax2.set_title("(b) 2026 Vocal MFCC PCA (Spectral Overlap vs. Genre)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Vocal MFCC PC1")
    ax2.set_ylabel("Vocal MFCC PC2")
    ax2.grid(True, ls=":")

    fig.savefig(OUT_DIR / "fig3_key_vs_timbre_paradox.png", facecolor=BG)
    plt.close(fig)
    print("Saved fig3_key_vs_timbre_paradox.png", flush=True)


def fig4_gpu_and_seams():
    gpu_ids = [f"GPU {i:02d}" for i in range(12)]
    scores = [245.86, 246.73, 245.98, 246.90, 247.08, 245.07, 246.31, 246.16, 245.36, 245.14, 244.52, 245.99]
    times = [7.17, 7.32, 7.06, 7.07, 7.28, 7.07, 7.03, 6.94, 7.18, 7.00, 6.28, 6.46]

    seams_data = json.loads(Path("projects/2026/analysis/editor/acestep_seams.json").read_text(encoding="utf-8"))
    sections = seams_data["sections"]
    seams = seams_data["seams"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.3]})
    fig.subplots_adjust(wspace=0.28, top=0.86, bottom=0.18, left=0.06, right=0.98)

    cols = [GREEN if i == 4 else C2009 for i in range(12)]
    bars = ax1.bar(gpu_ids, scores, color=cols, alpha=0.86, edgecolor="#ffffff", lw=0.7)
    ax1.set_ylim(243.5, 247.85)
    ax1.axhline(247.08, color=GREEN, ls="--", lw=0.9, alpha=0.7)
    ax1.annotate("Champion: GPU 04 (247.08)\n104.9M combos in 7.28s",
                 xy=(4, 247.08), xytext=(4.8, 247.32),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1), fontsize=8.2, color=GREEN, fontweight="bold")
    for b, t in zip(bars, times):
        ax1.text(b.get_x() + b.get_width() / 2, 243.65, f"{t:.1f}s", ha="center", va="bottom",
                 fontsize=7.0, color="#ffffff", fontweight="bold", rotation=90)
    ax1.set_xticks(range(len(gpu_ids)))
    ax1.set_xticklabels(gpu_ids, rotation=45, ha="right", fontsize=8.0)
    ax1.set_ylabel("Full-Song Joint Objective Score")
    ax1.set_title("(a) 12x NVIDIA L40S Search (1.26B Full-Song States)", fontsize=10.3, fontweight="bold", pad=10)
    ax1.grid(True, axis="y", ls=":")

    sec_colors = [C2009, GREEN, C2026, WARN, "#2563eb", "#db2777", "#0284c7"]
    for i, sec in enumerate(sections):
        s0, s1 = sec["start"], sec["end"]
        c = sec_colors[i % len(sec_colors)]
        ax2.barh(1.0, s1 - s0, left=s0, height=0.50, color=c, alpha=0.18, edgecolor=c, lw=1.2)
        short = sec["name"].split("\u2014")[0].strip().replace("Final Chorus", "Final")
        if "Verse 1" in short:
            short = "Verse 1\n(Locked)"
        ax2.text((s0 + s1) / 2, 1.0, short, ha="center", va="center", fontsize=7.8, fontweight="bold", color=TEXT)
        vs, ve = sec["first_vocal_start"], sec["last_vocal_end"]
        ax2.barh(0.32, ve - vs, left=vs, height=0.26, color=GREEN, alpha=0.78, edgecolor="#ffffff", lw=0.5)

    for sm in seams:
        s0, s1 = sm["seam_start"], sm["seam_end"]
        ax2.axvspan(s0, s1, color=VIOLET, alpha=0.16, zorder=4)
        ax2.barh(-0.30, s1 - s0, left=s0, height=0.28, color=VIOLET, alpha=0.92, edgecolor="#4c1d95", lw=0.7, zorder=5)
        ax2.text((s0 + s1) / 2, -0.56, f"S{sm['index']}", ha="center", va="top", fontsize=7.8, color=VIOLET, fontweight="bold")

    ax2.set_yticks([1.0, 0.32, -0.30])
    ax2.set_yticklabels(["6 Distinct Beds\n+ Locked Verse 1", "Real 2026 Vocals\n(Bit-Exact)", "ACE-Step 1.5\nSeam Repaint"], fontsize=8.4)
    ax2.set_xlabel("Timeline Position (seconds, 122.0 BPM, D major)")
    ax2.set_title("(b) Hybrid Division of Labor (Zero AI Drift on Vocals)", fontsize=10.3, fontweight="bold", pad=10)
    ax2.set_xlim(0, sections[-1]["end"] + 2)
    ax2.set_ylim(-0.78, 1.48)
    ax2.grid(True, axis="x", ls=":")

    fig.savefig(OUT_DIR / "fig4_gpu_and_seams.png", facecolor=BG)
    plt.close(fig)
    print("Saved fig4_gpu_and_seams.png", flush=True)


def main():
    df09 = load_cohort("2009")
    df26 = load_cohort("2026")
    fig1_tempo_dead_zone(df09, df26)
    ac = extract_spectral_and_mfcc()
    fig2_spectral_and_duration(ac)
    fig3_key_vs_timbre_paradox(df09, df26, ac)
    fig4_gpu_and_seams()


if __name__ == "__main__":
    main()
