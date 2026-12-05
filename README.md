<div align="center">

# MashLab

### GPU-Accelerated Pop Megamix Decomposition, 1.26-Billion-Combo Optimization & Generative Transition Engine

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Modal L40S](https://img.shields.io/badge/Modal-12×%20NVIDIA%20L40S-00D26A?style=for-the-badge&logo=nvidia&logoColor=white)](https://modal.com/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20Tensor%20Search-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ACE-Step 1.5](https://img.shields.io/badge/ACE--Step%201.5-Surgical%20Audio%20Repaint-A855F7?style=for-the-badge)](https://github.com/ACE-Step/ACE-Step-1.5)
[![BS-RoFormer](https://img.shields.io/badge/BS--RoFormer-12.97%20dB%20SDR-F59E0B?style=for-the-badge)](#-system-architecture)

*Reverse-engineering DJ Earworm's **United State of Pop 2009** down to millisecond-accurate stems — then scaling the math across **12 NVIDIA L40S GPUs** and **ACE-Step 1.5** audio inpainting to build **United State of Pop 2026** inside a zero-dependency Web DAW.*

[📄 Formal Research Paper (PDF)](paper/MashLab_2026_Paper.pdf) · [Markdown Paper](PAPER.md) · [Architecture](#-system-architecture) · [Pipeline Process](#-end-to-end-process-flow) · [Engineering Journey](#-the-engineering-journey-attempts-challenges--breakthroughs) · [Benchmarks](#-verified-benchmarks) · [Quickstart](#-quickstart)

</div>

---

## Why MashLab Exists

Making a DJ Earworm–caliber year-end pop megamix is an absurdly hard joint optimization problem across **audio signal processing, music theory, linguistics, and psychoacoustics**:

- You have **25 commercial pop songs** spanning wildly different tempos (`70–170 BPM`), keys, chord loops, vocal timbres, and sonic worlds (country-pop, dark synth-pop, alt-rock, soulful R&B).
- Matching *only* song key and BPM still sounds terrible: two songs in `D major` can have clashing bar-by-bar chord progressions (`I–V–vi–IV` vs `vi–IV–I–V`), vocal-vs-bed midrange mud, pinched formant artifacts from pitch shifting, syllable leaks at cut points, and jarring vibe jumps between sections.

**MashLab** solves this end-to-end in two modes:
1. **Study / Reverse-Engineering Mode (`2009`)**: Decomposes an existing megamix against its 25 source tracks using an indexed `float32` CQT + FFT cross-correlation decoder (**10/12 Top-1 accuracy**, **4.6 ms** median onset error, **<500 ms** full-library rematch).
2. **Creation Mode (`2026`)**: Separates all 25 hits on Modal L40S GPUs (**BS-RoFormer** + **HTDemucs-ft** + **Beat This!** + **Whisper large-v3 + wav2vec2 CTC**), runs a **12-GPU PyTorch CUDA evolutionary optimizer** evaluating **1,258,291,200 full-song arrangements**, welds section boundaries with **ACE-Step 1.5** surgical audio repainting, and puts the entire mix into a live interactive **Web Mashup Studio DAW** with real-time A/B switching.

> **📄 Formal Research Paper: [Why 2026 Pop Resists the Megamix (`paper/MashLab_2026_Paper.pdf`)](paper/MashLab_2026_Paper.pdf)** ([Markdown edition](PAPER.md)) — empirical measurements across all 50 separated tracks comparing 2009 vs. 2026 (4× larger `92–115 BPM` Tempo Dead Zone, `−415 Hz` darker mixes, `−48 s` streaming compression, and why 1.26 billion GPU evaluations still hit the Proxy-Objective Gap on human taste).

![Figure 1: Tempo Dead Zone Comparison (2009 vs 2026)](figures/fig1_tempo_dead_zone.png)

---

## 🏗 System Architecture

```mermaid
flowchart TB
    subgraph INGEST["1 · Ingestion & Cloud GPU Extraction (Modal L40S)"]
        direction LR
        YT["scripts/fetch.py<br/>Studio Audio Fetcher<br/>(Title & Live-Session Guard)"]
        SEP["scripts/separate_modal.py<br/>Parallel Modal L40S Farm"]
        BSR["BS-RoFormer<br/>12.97 dB SDR Vocals"]
        HTD["HTDemucs-ft<br/>Drums / Bass / Other"]
        BT["Beat This!<br/>Beats & Downbeats"]
        WSP["scripts/transcribe_modal.py<br/>Whisper large-v3 + wav2vec2 CTC<br/>(Word-Level Timestamps)"]
        YT --> SEP
        SEP --> BSR & HTD & BT
        BSR --> WSP
    end

    subgraph INDEX["2 · Core Library & Feature Tensorization (mashlab/)"]
        direction LR
        TMP["tempo.py<br/>Precise BPM & Key Optimization"]
        CQT["cqt.py<br/>Mmap CQT Cache +<br/>float32 SongFFTIndex"]
        LYR["lyrics.py<br/>Cross-Song Lyric &<br/>Theme Index"]
        TEN["Feature Tensor Extractor<br/>12-Bin Shifted Chroma · Onset Groove<br/>24-Band Spectral Carving · 16-MFCC · F0"]
        BSR & HTD & BT --> TMP & CQT & TEN
        WSP --> LYR & TEN
    end

    subgraph OPTIM["3 · 12-GPU Ultra-Math Combinatorial Engine (scripts/gpu_ultramath.py)"]
        direction TB
        PAIRS["Exact All-Pairs Phase Tensor<br/>236,544 Vocal × Bed × 4 Bar-Phase Pairs"]
        SHARDS["12× NVIDIA L40S Parallel Shards<br/>65,536 Full-Song Chromosomes / Step<br/>1,258,291,200 Total Evaluations (~7s/GPU)"]
        CHAMP["Global Full-Song Champion<br/>Zero Repeats · 6 Distinct Beds · Locked Verse 1"]
        TEN --> PAIRS --> SHARDS --> CHAMP
    end

    subgraph GLUE["4 · Generative Transition Glue & Studio DSP"]
        direction LR
        RB["mashlab/audio.py<br/>Rubber Band R3 (--pitch-hq)<br/>RBJ Vocal Polish EQ · Sidechain Master"]
        ACE["scripts/acestep_modal.py<br/>ACE-Step 1.5 (acestep-v15-turbo)<br/>26s Context · Explicit 3–5s Seam Repaint"]
        SPLICE["Bit-Exact Seam Splicer<br/>RMS Matching + Equal-Power Hann Xfade<br/>(100% Untouched Real Artist Vocals)"]
        CHAMP --> RB --> ACE --> SPLICE
    end

    subgraph UI["5 · Interactive Web Interfaces (viz/)"]
        direction LR
        DAW["Mashup Studio DAW (:8802)<br/>Multi-Lane Canvas · Live Rubber Band Render<br/>Violet ACE-Step Overlay · Live GPU/Raw A/B"]
        MC["GPU Mission Control (:8808)<br/>Live Telemetry HUD · Stem Waveform<br/>Pipeline Progress Visualizer"]
        SPLICE --> DAW
        RB --> DAW
        SEP -. telemetry .-> MC
    end
```

---

## 🔄 End-to-End Process Flow

How raw songs transform into a GPU-glued studio master without degrading the real artists' voices:

```mermaid
flowchart LR
    A["25 Source Hits<br/>(2026 Top Chart)"] --> B["Modal L40S Stem Farm<br/>4m 27s for all 25 tracks"]
    B --> C["Whisper large-v3 +<br/>wav2vec2 CTC Alignment<br/>(25/25 Tracks · Word Bounds)"]
    C --> D["Master Key / BPM Solver<br/>D major @ 122.0 BPM<br/>(17/25 tracks within ±2 st)"]
    D --> E["12× L40S Joint Search<br/>1.26 Billion Combos<br/>Chroma + Groove + Carve + Timbre"]
    E --> F["Rubber Band R3 Render<br/>tight_bounds() Clamping<br/>RBJ Chest-Warmth EQ"]
    F --> G["ACE-Step 1.5 on L40S<br/>Repaint ONLY 3–5s Seams<br/>(0.34s Diffusion / Seam)"]
    G --> H["Hybrid & Seam Masters<br/>+ Live Web DAW A/B"]
```

### Surgical Seam Repainting (How Real Vocals Stay 100% Bit-Exact)

```mermaid
sequenceDiagram
    participant Mix as Rendered 2026 Master (44.1 kHz)
    participant Win as 26s Context Window
    participant GPU as Modal L40S (ACE-Step 1.5 Turbo)
    participant Out as Final GPU-Glued Master

    Mix->>Win: Extract [seam_start - 10s .. seam_end + 10s]
    Note over Win: Model hears 10s of outgoing song<br/>AND 10s of incoming song
    Win->>GPU: task_type="repaint", chunk_mask_mode="explicit"<br/>repainting_start=10.0s, repainting_end=14.0s<br/>bpm=122, keyscale="D major", thinking=False
    GPU-->>Win: 48 kHz repainted bridge (0.34s diffusion + VAE decode)
    Win->>Out: Resample to 44.1 kHz, match surrounding RMS,<br/>equal-power Hann crossfade ONLY across [seam_start, seam_end]
    Note over Out: Non-seam audio stays 100% bit-exact original stems<br/>ZERO AI voice drift on real 2026 singers
```

---

## 🧪 The Engineering Journey: Attempts, Challenges & Breakthroughs

Great engineering repos don't hide the ugly iterations — every major architectural decision in MashLab came from listening critically to a broken render, diagnosing the physical/mathematical root cause, and fixing it at the layer where it actually lived.

| Iteration | What We Tried | What Went Wrong (Symptom) | Root Cause Discovered | Breakthrough Fix |
| :--- | :--- | :--- | :--- | :--- |
| **Attempt 1**<br>*Legacy Audit* | Audited 15 standalone 2009 scripts (`align.py`, `decode.py`, `stitch.py`, etc.) | `08_you_found_me` detected at `82.70 BPM` (wrong); high-freq artifacts; minute-long rematches; corrupted WAV caches | `stretch_frames` had an inverted anti-aliasing condition; un-indexed CQT scans; unguarded concurrent WAV writes & path traversal | Refactored into `mashlab/` library; fixed `precise_bpm` (`75.995 BPM`); built mmap CQT + `float32` `SongFFTIndex` (**482 ms** across 25 songs) + per-key locking |
| **Attempt 2**<br>*Cloud GPU Burst* | Moved stem separation & Whisper CTC transcription to Modal L40S GPUs | `RuntimeError: libcublas.so.12 not found`; `20_back_to_friends` returned **0 words**; 3 fetched songs were live COLORS sessions/remixes | PyTorch shipped CUDA 13 while `ctranslate2` needed cu12; Silero VAD mistook reverb-drenched alt-rock for noise; loose `yt-dlp` query matching | Pinned `nvidia-cublas-cu12` + `LD_LIBRARY_PATH`; added automatic `vad_filter=False` fallback (recovered 193 words, **25/25** CTC aligned); hardened `fetch.py` filters |
| **Attempt 3**<br>*First 2026 Mix* | Auto-arranged single-lane sequential vocal cuts over hybrid stems | *"Missing the spice — clean cuts feel sterile, slow ballads slam into chipmunk speeds"* | Single vocal lane with hard cuts; half-time songs had `phase_beats` off by 2× (used native beat duration instead of stretched master beats); allowed `0.73×–1.36×` stretch | Multi-lane overlapping crossfade stacking; tempo-synced filtered ping-pong vocal throw echoes; fixed stretched phase math; strict `[0.88×, 1.15×]` stretch bounds |
| **Attempt 4**<br>*Vocal Quality* | Rendered vocals with Rubber Band `--formant` in `Eb major` | *"Vocals sound muddied, like they're coming from the throat, not the chest"* | **Triple bug:** (1) Rubber Band's cepstral `--formant` creates hollow comb-filtering on small `±1–3 st` shifts; (2) `Eb major` forced `-4/-5/+6 st` shifts; (3) uncarved `420 Hz` boxiness | Moved Master Key to **`D major @ 122 BPM`** (17/25 hits within `0..±2 st`); dropped `--formant` under `4 st` (`--fine --pitch-hq`); added zero-phase RBJ `polish_vocals()` EQ |
| **Attempt 5**<br>*Narrative & Clean Hooks* | Curated poetic storyboard across sections | Whisper picked quiet `-6.6 dB` outro whispers (*Ophelia*) & background adlibs; blind `+0.26s` tail padding leaked stray next-line syllables (`"Tell"`, `"Baby"`, `"when we"`); *Choosin' Texas* clashed next to *Dracula* | Fixed tail padding ignored adjacent CTC word boundaries; country twang placed adjacent to dark synth-pop; Verse 1 sounded *magic* while other sections lagged | Audited RMS/confidence to swap in full-voice chorus hooks; built `tight_bounds()` word-boundary clamping; isolated sonic vibes per section |
| **Attempt 6**<br>*12-GPU Ultra-Math* | Reverse-engineered *why* Verse 1 felt perfect and ran a **12× L40S** evolutionary search | Initial per-section GPU search reused the single top bed & repeated peak phrases across sections | Independent per-section objectives had no global cross-section deduplication or bed-diversity constraint | Converted to a **joint full-song chromosome** across **12 L40S GPUs**: **1,258,291,200** full-song evaluations (~7s/GPU), zero repeats, 6 distinct beds, bar-phase chord locking |
| **Attempt 7**<br>*Generative Glue* | Evaluated Suno vs open-weight music inpainting to patch transitions seamlessly | Suno's ContentID/lyric filters block commercial vocal uploads; full-song AI `cover` turns real singers into generic AI voices | Needed a model with explicit temporal masking that hears both sides of a transition without touching real vocal regions | Deployed **ACE-Step 1.5** (`acestep-v15-turbo`) on Modal L40S with 26s context windows & explicit 3–5s seam masks (`0.34s` diffusion/seam) + live DAW A/B overlay |

---

## 📐 The "Ultra-Math" Objective Function (`12 × L40S`)

Why did **Verse 1** (*Man I Need* `+1st` → *Boston* `+2st` → *So Easy* `-1st` over *Man I Need* + *Stateside*) lock together while naive key-matched mixes felt disjointed? We formalized that acoustic pocket into a fused CUDA tensor objective evaluated **1.26 billion times** across 12 L40S GPUs:

$$
\mathcal{J}(\mathbf{b}, \mathbf{v}) \;=\; \sum_{i=1}^{K} \underbrace{\max_{\phi \in \{0,1,2,3\}} \Big(3.2\,\langle \mathbf{C}^{v}_i, \text{roll}(\mathbf{C}^{b}_{s(i)}, 4\phi)\rangle + 1.1\,\langle \mathbf{O}^{v}_i, \text{roll}(\mathbf{O}^{b}_{s(i)}, 8\phi)\rangle - 0.65\,\widetilde{\langle \mathbf{S}^{v}_i, \mathbf{S}^{b}_{s(i)}\rangle} + 0.9\,q_i\Big)}_{\text{Exact Bar-Phase Chord Lock + Groove Pocket + Spectral Carving + Pitch/Stretch Quality}}
$$

$$
+\; \sum_{\text{adj }(i,j)} \underbrace{\Big(2.0\,\langle \mathbf{M}_i, \mathbf{M}_j\rangle + 1.2\,\exp\!\Big(-\tfrac{|f^{\text{end}}_i - f^{\text{start}}_j|}{4.5}\Big)\Big)}_{\text{Vocal Timbre Continuity (MFCC) + Melodic Voice-Leading}} \;+\; \mathcal{R}_{\text{energy, anchor}} \;-\; \lambda_{\text{dup}}\,\text{Dup}(\mathbf{v}) \;-\; \lambda_{\text{bed}}\,\text{Dup}(\mathbf{b})
$$

- **Beat-by-beat Chroma Roll (`φ ∈ {0,1,2,3}`):** Finds the exact bar of the 4-bar bed loop where chord changes align with the vocal melody.
- **Negative Spectral Overlap (Carving):** Penalizes frequency masking in 24 mel bands so lead vocals sit in open headroom rather than fighting synths/guitars.
- **MFCC Timbre Anchor:** Anchors cohesive sections to Verse 1's warm soulful vocal profile (or Verse 2's heartbreak alt-pop profile) while enforcing zero repeated vocal clips and 6 distinct backbone beds across the full song.

---

## 📊 Verified Benchmarks

| Subsystem | Metric | Result | Hardware / Notes |
| :--- | :--- | :--- | :--- |
| **2009 Decoder Benchmark** (`scripts/benchmark.py`) | Top-1 Song Identification | **10 / 12** (leak-free) | `SongFFTIndex` (`float32` CQT + FFT xcorr) |
| **2009 Decoder Benchmark** | Exact Semitone Transposition | **10 / 10 (100%)** | Integer semitone search |
| **2009 Decoder Benchmark** | Median Onset Alignment Error | **4.6 ms** | Sub-frame phase-locked onset matching |
| **25-Song Rematch Latency** | Full Library Search | **482 ms** | Persistent mmap CQT cache + `float32` FFT |
| **2026 Cloud Stem Farm** (`separate_modal.py`) | 25 Songs × (BS-RoFormer + HTDemucs + Beat This!) | **4m 27s total** | Parallel Modal **NVIDIA L40S** containers |
| **2026 Lyrics Alignment** (`transcribe_modal.py`) | Whisper large-v3 + wav2vec2 CTC | **25 / 25 (100%)** | Zero failed tracks (`vad_filter=False` fallback) |
| **12-GPU Ultra-Math Search** (`gpu_ultramath.py`) | Full-Song Arrangements Evaluated | **1,258,291,200** | **12× L40S** (`~7.0s` compute / GPU, `61s` wall-clock) |
| **ACE-Step 1.5 Seam Repaint** (`acestep_modal.py`) | Diffusion Time per Transition Seam | **0.34 s** (`1.5s` w/ VAE) | `acestep-v15-turbo` (8 steps) on **L40S**; **6/6** seams in `38.4s` |

---

## 🎛 Interactive Web Studio & GPU Mission Control

### 1. Mashup Studio DAW (`http://localhost:8802`)
A custom zero-framework HTML5 Canvas + WebAudio DAW ([viz/editor.html](viz/editor.html), [scripts/editor_server.py](scripts/editor_server.py)):
- **Glowing Violet `⚡ ACE-Step 1.5 GPU` Overlay:** Highlights every GPU-repainted transition column across all DAW lanes with one-click seam jump pills (`⚡ 0:12`, `⚡ 0:39`, `⚡ 0:59`, `⚡ 1:23`, `⚡ 1:47`, `⚡ 2:03`).
- **Live Mid-Playback A/B Toggle:** Flip instantaneously between **`⚡ GPU Seams Master`**, **`⚡ GPU Hybrid`**, and **`🎛️ Raw Clips`** without stopping playback.
- **Full Non-Destructive Editing:** Drag clips (½-beat grid snap), trim edges, `⌥ + drag` to slip source audio inside a clip, `[` / `]` to transpose semitones, per-clip pan/fade/echo/EQ, live cross-song Lyric Search & Song Pool drag-in, and one-click mastered stereo WAV + stem export.

### 2. GPU Mission Control (`http://localhost:8808`)
A real-time cyberpunk telemetry HUD ([viz/gpu_mission_control.html](viz/gpu_mission_control.html), [scripts/gpu_viz_server.py](scripts/gpu_viz_server.py)) streaming live Modal L40S worker logs, stem completion progress, and real-time audio waveform metrics.

---

## ⚡ Quickstart

### Prerequisites
- **Python 3.11+**, **ffmpeg**, and **Rubber Band CLI** (`brew install ffmpeg rubberband` on macOS)
- **Modal** account (`modal token new`) for L40S GPU bursting (separation, CTC transcription, 12-GPU Ultra-Math, ACE-Step 1.5 repainting)

```bash
# 1. Clone & install
git clone https://github.com/ahnafaf/mashlab.git
cd mashlab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Full 2026 Pipeline

```bash
# 1. Initialize 2026 project & fetch studio sources (copyrighted audio is gitignored)
python scripts/plan_2026.py init --top 25
python scripts/fetch.py --project 2026

# 2. Separate all 25 tracks on Modal L40S (BS-RoFormer + HTDemucs-ft + Beat This!)
python -m modal run scripts/separate_modal.py --project 2026

# 3. Transcribe & CTC force-align word timestamps on Modal L40S
python -m modal run scripts/transcribe_modal.py --project 2026

# 4. Extract tempo/key features & optimize Master Key / BPM (D major @ 122 BPM)
python scripts/features.py --project 2026
python scripts/plan_2026.py analyze --project 2026 --bpm 122.0 --key "D major"

# 5. Compile curated baseline + unleash 12× L40S Ultra-Math (1.26B combos)
python scripts/compose_2026.py
python -m modal run scripts/gpu_ultramath.py

# 6. Musically repaint all section seams with ACE-Step 1.5 on Modal L40S
python -m modal run scripts/acestep_modal.py --project 2026

# 7. Launch the Web Mashup Studio DAW (http://localhost:8802)
python scripts/editor_server.py --project 2026 --port 8802
```

### Study / Benchmark the 2009 Reference Mashup

```bash
python scripts/decode_mashup.py --project 2009
python scripts/benchmark.py
python scripts/editor_server.py --project 2009 --port 8801
```

---

## 📂 Repository Structure

```text
mashlab/
├── mashlab/                         # Unified core audio, MIR & arrangement library
│   ├── project.py                   # Multi-project path & stem resolver (2009 / 2026)
│   ├── audio.py                     # Rubber Band R3 (--pitch-hq), RBJ vocal polish EQ, echo, mastering
│   ├── tempo.py                     # Precise beat/downbeat BPM & optimal key/tempo transposition
│   ├── cqt.py                       # Persistent mmap CQT disk cache & float32 SongFFTIndex
│   ├── lyrics.py                    # Word-level CTC lyric search & cross-song theme discovery
│   ├── decoder.py                   # Unified multi-layer mashup decoder
│   ├── planner.py                   # Master Key/BPM optimization & backbone bed ranking
│   └── arranger.py                  # Phase-locked vocal phrase extraction & draft arranger
├── scripts/                         # CLIs & Modal L40S GPU workers
│   ├── separate_modal.py            # Parallel L40S BS-RoFormer + HTDemucs-ft + Beat This!
│   ├── transcribe_modal.py          # L40S Whisper large-v3 + wav2vec2 CTC alignment
│   ├── gpu_ultramath.py             # 12× L40S PyTorch CUDA 1.26B-combo full-song optimizer
│   ├── acestep_modal.py             # L40S ACE-Step 1.5 surgical transition seam repainter
│   ├── compose_2026.py              # Vibe-cohesive D major storyboard + word-boundary clamping
│   ├── editor_server.py             # Thread-safe Mashup Studio DAW backend & master exporter
│   ├── gpu_viz_server.py            # Live GPU Mission Control backend
│   ├── fetch.py / beats.py / features.py / plan_2026.py / benchmark.py
├── viz/
│   ├── editor.html                  # Zero-dependency WebAudio/Canvas Mashup Studio DAW
│   └── gpu_mission_control.html     # Live Modal GPU telemetry & stem progress HUD
├── projects/2026/
│   ├── songs.json                   # Top 25 2026 track manifest (metadata only, no audio)
│   └── analysis/
│       ├── features.csv             # Extracted BPM, musical key & Camelot codes
│       ├── plan_report.md           # Key/BPM optimization & backbone compatibility report
│       └── editor/acestep_seams.json# Section boundaries & ACE-Step 1.5 transition windows
├── paper/MashLab_2026_Paper.pdf     # Formal academic PDF research paper (zero em dashes, 4 empirical figures)
├── figures/                         # 300 DPI white-background empirical figures (2009 vs. 2026)
├── PAPER.md                         # Markdown companion to the formal research paper
├── songs.json / songs_2026.json     # 2009 & 2026 song catalogs (metadata only)
└── requirements.txt
```

---

## ⚖️ Audio & Copyright Notice

No copyrighted audio files, separated stems, lyrics transcripts, or rendered mashup WAVs are committed to this repository. All audio paths (`audio/`, `projects/*/audio/`, `*.wav`, `*.mp3`, `projects/*/analysis/lyrics/`) are strictly excluded via `.gitignore`. MashLab is a research and creative audio DSP toolkit designed to operate on audio you lawfully own or license.
