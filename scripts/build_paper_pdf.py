"""Build the formal academic research paper PDF (paper/MashLab_2026_Paper.pdf)
and clean zero-em-dash Markdown companion (PAPER.md).

Enforces strictly ZERO em dashes (U+2014, &mdash;, &#8212;) across all prose,
tables, captions, and headings.
"""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
PAPER_DIR = ROOT / "paper"
PAPER_DIR.mkdir(parents=True, exist_ok=True)
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def img_data_uri(name: str) -> str:
    p = FIG_DIR / name
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def assert_zero_em_dashes(text: str, label: str) -> None:
    forbidden = ["\u2014", "&mdash;", "&#8212;", "&#x2014;"]
    for tok in forbidden:
        if tok in text:
            idx = text.index(tok)
            snippet = text[max(0, idx - 40) : idx + 40].replace("\n", " ")
            raise AssertionError(f"EM DASH DETECTED in {label}: {snippet!r}")


def build_html() -> str:
    f1 = img_data_uri("fig1_tempo_dead_zone.png")
    f2 = img_data_uri("fig2_spectral_and_duration.png")
    f3 = img_data_uri("fig3_key_vs_timbre_paradox.png")
    f4 = img_data_uri("fig4_gpu_and_seams.png")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Why 2026 Pop Resists the Megamix</title>
<style>
  @page {{
    size: letter portrait;
    margin: 0.68in 0.72in 0.70in 0.72in;
    @top-left {{
      content: "Why 2026 Pop Resists the Megamix";
      font-family: "Times New Roman", Georgia, serif;
      font-size: 8.5pt;
      font-style: italic;
      color: #555;
    }}
    @top-right {{
      content: "MashLab Technical Report (2026)";
      font-family: "Times New Roman", Georgia, serif;
      font-size: 8.5pt;
      color: #555;
    }}
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 9pt;
      color: #333;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", "Georgia", serif;
    font-size: 9.35pt;
    line-height: 1.34;
    color: #111827;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}
  .title-block {{
    text-align: center;
    padding-bottom: 12pt;
    border-bottom: 1.4pt solid #111827;
    margin-bottom: 14pt;
  }}
  .venue {{
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #4b5563;
    margin-bottom: 6pt;
  }}
  h1 {{
    font-size: 17.5pt;
    line-height: 1.22;
    font-weight: 700;
    margin: 0 0 6pt 0;
    color: #000;
  }}
  .subtitle {{
    font-size: 10.5pt;
    font-style: italic;
    color: #374151;
    margin: 0 0 10pt 0;
  }}
  .author {{
    font-size: 10.5pt;
    font-weight: 600;
    margin: 0;
  }}
  .affil {{
    font-size: 9pt;
    color: #4b5563;
    margin: 2pt 0 0 0;
  }}
  .abstract {{
    background: #f8fafc;
    border: 0.75pt solid #cbd5e1;
    border-left: 2.5pt solid #1d4ed8;
    padding: 10pt 13pt;
    margin: 0 0 14pt 0;
    font-size: 9.5pt;
    line-height: 1.42;
  }}
  .abstract-title {{
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.5pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #1d4ed8;
    margin: 0 0 4pt 0;
  }}
  h2 {{
    font-size: 12pt;
    font-weight: 700;
    color: #000;
    margin: 15pt 0 6pt 0;
    padding-bottom: 2pt;
    border-bottom: 0.6pt solid #d1d5db;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #111827;
    margin: 10pt 0 4pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 7pt 0;
  }}
  ul, ol {{
    margin: 4pt 0 8pt 0;
    padding-left: 18pt;
  }}
  li {{
    margin-bottom: 3.5pt;
  }}
  code {{
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 8.6pt;
    background: #f3f4f6;
    padding: 0.5pt 3pt;
    border-radius: 2pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10pt 0 12pt 0;
    font-size: 8.8pt;
    line-height: 1.32;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  caption {{
    caption-side: top;
    text-align: left;
    font-size: 9pt;
    font-weight: 700;
    color: #111827;
    margin-bottom: 5pt;
  }}
  thead th {{
    border-top: 1.4pt solid #111827;
    border-bottom: 0.8pt solid #111827;
    padding: 4.5pt 6pt;
    text-align: left;
    font-weight: 700;
    background: #f9fafb;
  }}
  tbody td {{
    padding: 4pt 6pt;
    border-bottom: 0.4pt solid #e5e7eb;
    vertical-align: top;
  }}
  tbody tr:last-child td {{
    border-bottom: 1.4pt solid #111827;
  }}
  td.num, th.num {{
    text-align: center;
    white-space: nowrap;
  }}
  figure {{
    margin: 7pt 0 9pt 0;
    padding: 3pt 0 0 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure img {{
    width: 100%;
    height: auto;
    display: block;
    border: 0.5pt solid #e5e7eb;
  }}
  figcaption {{
    text-align: justify;
    font-size: 8.7pt;
    line-height: 1.36;
    color: #374151;
    margin-top: 5pt;
  }}
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 8pt 0 10pt 0;
    padding: 7pt 10pt;
    background: #f9fafb;
    border: 0.5pt solid #e5e7eb;
    break-inside: avoid;
  }}
  .eq-body {{
    flex: 1;
    text-align: center;
    font-family: "Times New Roman", Georgia, serif;
    font-size: 10pt;
    font-style: italic;
  }}
  .eq-num {{
    font-size: 9.2pt;
    color: #4b5563;
    margin-left: 10pt;
  }}
  .quote-box {{
    margin: 7pt 14pt;
    padding: 6pt 10pt;
    border-left: 2pt solid #6b7280;
    background: #f9fafb;
    font-size: 9.2pt;
    font-style: italic;
    color: #1f2937;
    break-inside: avoid;
  }}
  .refs {{
    font-size: 8.7pt;
    line-height: 1.38;
  }}
  .refs li {{
    margin-bottom: 4pt;
  }}
</style>
</head>
<body>

<div class="title-block">
  <div class="venue">MashLab Empirical Audio Systems Report</div>
  <h1>Why 2026 Pop Resists the Megamix: Structural Fragmentation, Psychoacoustic Failure Modes, and the Limits of Mathematical Taste</h1>
  <div class="subtitle">An Empirical Comparison of Billboard Top-25 Cohorts (2009 vs. 2026) via Stem Decomposition, 1.26-Billion-State GPU Optimization, and Surgical Audio Inpainting</div>
  <div class="author">Ahnaf Ahsan</div>
  <div class="affil">MashLab Project · github.com/ahnafaf/mashlab · December 2026</div>
</div>

<div class="abstract">
  <div class="abstract-title">Abstract</div>
  We built an end-to-end audio decomposition, combinatorial optimization, and generative transition system (<b>MashLab</b>) to reverse-engineer DJ Earworm's <i>United State of Pop 2009</i> and construct an equivalent 25-song year-end megamix for 2026. We separated and word-aligned 50 commercial tracks (25 from 2009, 25 from 2026) on cloud NVIDIA L40S GPUs, evaluated <b>1,258,291,200</b> full-song arrangements across 12 parallel L40S GPUs, and deployed open-weight diffusion repainting (<b>ACE-Step 1.5</b>) to bridge section transitions without altering real artist vocals. Direct acoustic measurement across both cohorts refutes common intuitions and explains why modern pop is structurally harder to align than the 2009 to 2015 era: (1) musical key is <i>not</i> the bottleneck (2026 is tighter at <b>2.24 st</b> mean shift vs. <b>2.48 st</b> in 2009); (2) tracks in the mathematically un-foldable <b>92 to 115 BPM Tempo Dead Zone</b> quadrupled from <b>8%</b> (2/25) in 2009 to <b>32%</b> (8/25) in 2026, raising minimum mean time-stretch distortion by <b>+22.4%</b> (12.21% to 14.94%); (3) 2026 instrumentals are <b>415 Hz darker</b> (1,635 Hz vs. 2,050 Hz centroid), pushing backing tracks into lower-midrange vocal collision, while mean track duration shrank <b>47.8 seconds</b> (-19.6%), eliminating clean intros and breaks; and (4) even after 1.26 billion GPU evaluations, purely acoustic objectives hit a hard <b>Proxy-Objective Gap</b> across listener fatigue, cultural genre semiotics, lyrical narrative coherence, and negative space.
</div>

<h2>1. Introduction</h2>
<p>
  Constructing a coherent year-end pop megamix from 25 commercial hits is a tightly coupled problem spanning digital signal processing, music information retrieval, linguistics, and psychoacoustics. During the 2009 to 2015 dance-pop boom, master producers such as DJ Earworm routinely wove 25 Billboard hits onto a single tempo and harmonic grid with minimal pitch or time distortion. When we attempted to build an equivalent system for the 2026 chart using modern neural stem separation, forced lyric alignment, and 12-GPU combinatorial optimization, we observed that standard harmonic and rhythmic alignment rules produced far worse perceptual results on 2026 songs than on 2009 songs.
</p>
<p>
  Rather than speculating about generational style shifts, we measured both 25-song cohorts directly from studio-separated stems and logged every failure mode encountered during iterative mixing. This paper documents our empirical findings across two questions: first, what measurable acoustic and structural changes make 2026 pop harder to align than 2009 to 2015 pop; second, why human musical taste still outsmarts 1.26 billion GPU-evaluated arrangements, and how a hybrid division of labor resolves the gap.
</p>

<h2>2. Experimental Setup and Datasets</h2>
<p>
  All statistics in this study come from two complete 25-track cohorts processed through an identical pipeline in <b>MashLab</b>:
</p>
<ul>
  <li><b>2009 Cohort (N = 25):</b> The exact 25 Billboard Hot 100 tracks sampled in DJ Earworm's <i>United State of Pop 2009 (Blame It on the Pop)</i>, mastered at 130.0 BPM in D major, plus the reference megamix itself as ground truth.</li>
  <li><b>2026 Cohort (N = 25):</b> The top 25 non-holiday 2026 chart hits, spanning country-pop (<i>Choosin' Texas</i>, <i>Be Her</i>), soulful pop (<i>Man I Need</i>, <i>So Easy</i>), psychedelic synth-pop (<i>Dracula</i>), mainstream pop (<i>The Fate of Ophelia</i>, <i>Opalite</i>), alt-rock and heartbreak indie (<i>Back to Friends</i>, <i>Hate That I Made You Love Me</i>, <i>Babydoll</i>), ballads (<i>Ordinary</i>, <i>Risk It All</i>), and rap/R&amp;B (<i>Janice STFU</i>, <i>Folded</i>).</li>
</ul>
<p>
  Every track was separated on Modal NVIDIA L40S GPUs using <b>BS-RoFormer</b> (<code>model_bs_roformer_ep_317_sdr_12.9755.ckpt</code>, 12.97 dB SDR vocals) and <b>HTDemucs-ft</b> (drums, bass, other). Beat and downbeat grids were extracted via <b>Beat This!</b>, and word-level vocal timestamps were generated via <b>faster-whisper large-v3</b> followed by <b>wav2vec2</b> CTC forced alignment (25/25 tracks aligned). On the 2009 reference benchmark, our <code>float32</code> CQT and FFT index achieved <b>10/12</b> Top-1 track identification, <b>10/10</b> exact semitone transposition, and <b>4.6 ms</b> median onset error in <b>482 ms</b> across all 25 songs. Spectral centroids, MFCCs, chroma entropy, and rhythmic autocorrelation were computed at 22,050 Hz across each song's central 60-second body.
</p>

<h2>3. Empirical Comparison: 2009 vs. 2026</h2>
<p>
  Table 1 summarizes the measured structural and acoustic differences between the two cohorts. Several widely held assumptions fail immediately upon measurement. Key dispersion is slightly <i>better</i> in 2026 than in 2009, and rhythmic grid quantization (beat autocorrelation) is virtually identical. Instead, the difficulty concentrates sharply in four specific physical dimensions: tempo dead-zone crowding, darker low-mid spectral balance, song duration compression, and lyrical fragmentation.
</p>

<table>
  <caption>Table 1. Acoustic and structural comparison of the 2009 and 2026 Top-25 cohorts (N = 25 tracks each).</caption>
  <thead>
    <tr>
      <th>Measured Property</th>
      <th class="num">2009 Cohort</th>
      <th class="num">2026 Cohort</th>
      <th>Observed Mixing Impact</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Mean Track Duration</td>
      <td class="num"><b>243.8 s</b> (4:04)</td>
      <td class="num"><b>196.0 s</b> (3:16)</td>
      <td><b>-47.8 s (-19.6%)</b>; eliminates clean intros and isolated breaks</td>
    </tr>
    <tr>
      <td>Tracks in 118 to 134 BPM Pop Grid</td>
      <td class="num"><b>40.0%</b> (10/25)</td>
      <td class="num"><b>32.0%</b> (8/25)</td>
      <td>Smaller natural four-on-the-floor backbone pool</td>
    </tr>
    <tr>
      <td>Tracks in 92 to 115 BPM Dead Zone</td>
      <td class="num"><b>8.0%</b> (2/25)</td>
      <td class="num"><b>32.0%</b> (8/25)</td>
      <td><b>4x increase</b> in mathematically un-foldable tempos</td>
    </tr>
    <tr>
      <td>Octave-Folded BPM Std. Dev.</td>
      <td class="num"><b>20.6 BPM</b></td>
      <td class="num"><b>24.1 BPM</b></td>
      <td><b>+17.0% wider</b> effective tempo scatter after folding</td>
    </tr>
    <tr>
      <td>Minimum Mean Time-Stretch Floor</td>
      <td class="num"><b>12.21%</b> (@132 BPM)</td>
      <td class="num"><b>14.94%</b> (@123 BPM)</td>
      <td><b>+22.4% more</b> unavoidable stretch distortion at optimum</td>
    </tr>
    <tr>
      <td>Optimal Key Mean |Semitone Shift|</td>
      <td class="num"><b>2.48 st</b> (56% &le;2 st)</td>
      <td class="num"><b>2.24 st</b> (64% &le;2 st)</td>
      <td>Key dispersion is <i>not</i> the cause of 2026 difficulty</td>
    </tr>
    <tr>
      <td>Major / Minor Key Split</td>
      <td class="num">68% / 32%</td>
      <td class="num">80% / 20%</td>
      <td>Higher share of major-key songs in 2026</td>
    </tr>
    <tr>
      <td>Instrumental Spectral Centroid</td>
      <td class="num"><b>2,050 Hz</b></td>
      <td class="num"><b>1,635 Hz</b></td>
      <td><b>-415 Hz darker</b>; crowds 250 to 600 Hz vocal warmth band</td>
    </tr>
    <tr>
      <td>Vocal Spectral Centroid</td>
      <td class="num"><b>2,853 Hz</b></td>
      <td class="num"><b>2,550 Hz</b></td>
      <td><b>-303 Hz darker</b>; warmer, breathier vocals mask faster</td>
    </tr>
    <tr>
      <td>Vocal Pairwise MFCC Distance</td>
      <td class="num">0.2221 (p90: 0.422)</td>
      <td class="num">0.1701 (p90: 0.307)</td>
      <td>Coarse spectral distance shrinks despite larger genre gaps</td>
    </tr>
    <tr>
      <td>Instrumental Pairwise MFCC Distance</td>
      <td class="num">0.0532 (p90: 0.104)</td>
      <td class="num">0.0379 (p90: 0.077)</td>
      <td>Modern loudness mastering homogenizes broad EQ curves</td>
    </tr>
    <tr>
      <td>Harmonic Entropy / Beat Pulse Strength</td>
      <td class="num">3.561 bits / 0.788</td>
      <td class="num">3.559 bits / 0.799</td>
      <td>Chord complexity and DAW grid tightness remain unchanged</td>
    </tr>
  </tbody>
</table>

<h2>4. Why 2026 Songs Are Harder to Align Than 2009 to 2015</h2>

<h3>4.1 The 92 to 115 BPM Tempo Dead Zone</h3>
<p>
  A single-grid megamix locks all tracks to a master pulse <i>B*</i>. Because human perception tolerates octave tempo equivalence (half-time and double-time feel), the minimum stretch ratio required for track <i>i</i> with native tempo <i>B<sub>i</sub></i> is:
</p>

<div class="eq-row">
  <div class="eq-body">r<sub>i</sub> = arg min<sub>r &isin; {{ B*/B<sub>i</sub>, B*/(2B<sub>i</sub>), 2B*/B<sub>i</sub> }}</sub> |r - 1|</div>
  <div class="eq-num">(1)</div>
</div>

<p>
  Equation (1) creates a severe geometric bottleneck between 92 and 115 BPM whenever <i>B*</i> lies in the energetic pop range (122 to 132 BPM). Tracks near <i>B*</i> (118 to 134 BPM) align near <i>r</i> &approx; 1.00. Slow tracks near <i>B*/2</i> (65 to 82 BPM) fold cleanly at half-time. Tracks in <b>92 to 115 BPM</b> cannot be doubled (95 &times; 2 = 190 BPM) and cannot be sped up to 126 to 130 BPM without a <b>+25% to +38%</b> time-stretch that destroys vocal phrasing and produces audible rhythmic whiplash.
</p>

<figure>
  <img src="{f1}" alt="Tempo Dead Zone and Stretch Floor Comparison">
  <figcaption><b>Figure 1.</b> (a) Native tempo histograms for 2009 and 2026. The 2009 chart splits bimodally into a club cluster (119 to 132 BPM) and a half-time cluster (67.5 to 81 BPM), leaving only 2 tracks in 92 to 115 BPM. In 2026, 8 tracks (32%) crowd into the dead zone. (b) Mean octave-folded time-stretch error across candidate master tempos, showing a +22.4% higher unavoidable floor in 2026 across the entire pop tempo range.</figcaption>
</figure>

<p>
  In 2009 (and similarly through the 2012 to 2015 EDM-pop era), ten of the 25 biggest hits sat inside 119 to 132 BPM (<i>Poker Face</i>, <i>Just Dance</i>, <i>Love Story</i>, <i>Right Round</i>, <i>Calle Ocho</i>, <i>I Gotta Feeling</i>, <i>Boom Boom Pow</i>, <i>You Belong With Me</i>, <i>Down</i>, <i>Hot N Cold</i>), and seven more sat cleanly at half-time (67.5 to 81 BPM). Only two tracks fell in 92 to 115 BPM (<i>Single Ladies</i> at 97 BPM and <i>Gives You Hell</i> at 100 BPM). Decoding DJ Earworm's actual 2009 vocal cues confirms how strongly he exploited this geometry: his median vocal time-stretch was just <b>3.2%</b> (mean 9.3%) and his median pitch shift was <b>1.0 semitone</b>.
</p>
<p>
  By contrast, eight of the 25 biggest 2026 tracks sit in the dead zone: <i>Back to Friends</i> (92.9), <i>I Knew It, I Knew You</i> (93.0), <i>Be By You</i> (94.0), <i>Hate That I Made You Love Me</i> (96.0), <i>I Just Might</i> (103.0), <i>Be Her</i> (111.0), <i>Choosin' Texas</i> (112.0), and <i>Dracula</i> (115.0). Clamping vocal ratios to the psychoacoustically natural window [0.88x, 1.15x] forces either a lower master tempo (122 BPM, trading away dance-floor lift) or explicit groove compromises on a third of the chart.
</p>

<h3>4.2 Darker Spectral Tilt (-415 Hz) and Pitch-Shifting Formant Artifacts</h3>
<p>
  Figure 2(a) shows a pronounced downward shift in brightness across the entire 2026 chart. In 2009, bright supersaw synths and sharp hi-hats placed instrumental centroids at <b>2,050 Hz</b> and vocals at <b>2,853 Hz</b>, leaving an 803 Hz vertical separation between bed and lead voice. In 2026, warm analog guitars, sub-heavy bass, and close-miked breathy vocals pull instrumental centroids down by <b>415 Hz</b> (to <b>1,635 Hz</b>) and vocals down by <b>303 Hz</b> (to <b>2,550 Hz</b>). When multiple modern stems are layered, energy accumulates immediately in the <b>250 to 600 Hz</b> lower-midrange chest band, producing muddiness.
</p>

<figure>
  <img src="{f2}" alt="Spectral Centroid Shift and Track Duration Compression">
  <figcaption><b>Figure 2.</b> (a) Instrumental versus vocal spectral centroids for all 50 tracks; stars mark cohort means, illustrating the -415 Hz instrumental and -303 Hz vocal shift toward the lower-midrange collision zone. (b) Track duration distributions showing a -47.8 s (-19.6%) contraction driven by streaming-era arrangement compression.</figcaption>
</figure>

<p>
  This darker tilt interacted destructively with a subtle pitch-shifting artifact we uncovered in <b>Rubber Band R3</b>. Enabling cepstral formant preservation (<code>--formant</code>) on small shifts (1 to 3 semitones) introduces hollow comb-filtering in the vocal throat region. Combined with an initial Eb major master key that forced -4 to +6 semitone shifts on core hooks, listeners immediately diagnosed the vocals as sounding <i>"muddied, coming from the throat, not the chest."</i> Three fixes eliminated the problem completely: (1) moving Master Key to <b>D major at 122.0 BPM</b> so 17 core 2026 tracks sit within 0 to 2 semitones; (2) disabling <code>--formant</code> below 4 semitones in favor of <code>--fine --pitch-hq</code>; and (3) applying a zero-phase RBJ biquad vocal polish chain (90 Hz high-pass to preserve chest warmth, -2.5 dB mud cut at 420 Hz, +1.5 dB presence at 2.8 kHz, and +2.4 dB high shelf at 5.2 kHz).
</p>

<h3>4.3 Streaming Compression and Stem Bleed</h3>
<p>
  Figure 2(b) quantifies a second structural shift: mean track duration fell from <b>243.8 s</b> (4:04) in 2009 to <b>196.0 s</b> (3:16) in 2026 (-19.6%), with chart hits like <i>Babydoll</i> (99.5 s) and <i>Janice STFU</i> (135.0 s) running under 2:15. Streaming-era songs minimize skip rates by bringing vocals in within seconds 1 to 5 and layering continuous reverb tails and adlibs across every bar boundary. This eliminates clean 8-bar instrumental loops and breaks naive phrase slicing: fixed tail padding (+0.26 s) routinely leaked stray next-line syllables (such as <i>"Tell"</i>, <i>"Baby"</i>, and <i>"when we"</i>), while Whisper's Silero VAD misclassified reverb-heavy vocals (<i>Back to Friends</i> returned 0 words until we added a <code>vad_filter=False</code> fallback). Clean phrasing required word-boundary clamping (<code>tight_bounds</code>) against CTC timestamps and automated RMS auditing to discard quiet outro whispers (for example, <i>The Fate of Ophelia</i> at 3:37 sat 6.6 dB below her full-voice chorus).
</p>

<h3>4.4 Lyrical Shift: Dancefloor Imperatives vs. Conversational Clauses</h3>
<p>
  Cross-song word frequency analysis across our CTC transcripts shows why 2009 narratives assembled almost effortlessly. The top shared words in 2009 were kinetic club imperatives: <i>down</i> (15 songs), <i>baby</i> (14), <i>love</i> (14), <i>girl</i> (10), <i>night</i> (9), <i>turn</i> (7), <i>hit</i> (6), <i>stop</i> (6), and <i>tonight</i> (6). Nearly any two hooks shared one setting and tolerated rapid rhythmic chopping (DJ Earworm's decoded 2009 vocal cues had a median duration of <b>0.54 s</b>). In 2026, shared vocabulary shifts to private, conversational heartbreak: <i>love</i> (16), <i>time</i> (11), <i>heart</i> (10), <i>alone</i> (6), <i>bed</i> (5), <i>leave</i> (5), and <i>kind of</i> (5). Multi-clause conversational lines (2.5 to 4.5 s) lose grammatical sense if chopped into half-second stabs.
</p>

<h2>5. Why Mathematical Optimization Still Fails on Taste</h2>
<p>
  During human evaluation of our D major mix, one specific pocket (Verse 1: <i>Man I Need</i> +1 st, <i>Boston</i> +2 st, and <i>So Easy</i> -1 st over <i>Man I Need</i> and <i>Stateside</i> drums) sounded immediately cohesive, while other key-matched sections felt disjointed. To test whether taste could be captured mathematically at scale, we formalized Verse 1's acoustic fingerprint into a fused PyTorch CUDA objective evaluating beat-by-beat 12-bin shifted chroma alignment across all 4 bar-phase offsets, 24-band spectral carving, rhythmic onset cross-correlation, 16-dim MFCC vocal timbre continuity, and melodic voice-leading:
</p>

<div class="eq-row">
  <div class="eq-body">J(b, v) = &Sigma;<sub>i</sub> max<sub>&phi;&isin;{{0..3}}</sub> [ 3.2&langle;C<sup>v</sup><sub>i</sub>, roll(C<sup>b</sup><sub>s(i)</sub>, 4&phi;)&rangle; + 1.1&langle;O<sup>v</sup><sub>i</sub>, roll(O<sup>b</sup><sub>s(i)</sub>, 8&phi;)&rangle; - 0.65 S<sub>overlap</sub> + 0.9 q<sub>i</sub> ] + &Sigma;<sub>adj</sub> [ 2.0&langle;M<sub>i</sub>, M<sub>j</sub>&rangle; + 1.2 exp(-|&Delta;f<sub>0</sub>|/4.5) ] - &lambda;<sub>dup</sub> Dup(b, v)</div>
  <div class="eq-num">(2)</div>
</div>

<p>
  We dispatched <b>12 parallel NVIDIA L40S GPUs</b> on Modal to evaluate <b>1,258,291,200</b> full-song arrangements across 236,544 exact phase-locked vocal-bed pairs (about 7.0 seconds of compute per GPU; Figure 4a). The optimizer reliably discovered harmonically tight, mud-free pockets, yet exposed four irreducible dimensions of human taste that proxy metrics miss:
</p>

<figure>
  <img src="{f3}" alt="Key Transposition Cost and Vocal Timbre PCA Paradox">
  <figcaption><b>Figure 3.</b> (a) Mean absolute semitone shift across all 12 major keys confirms that 2026 is slightly easier to pitch-match than 2009. (b) Two-dimensional PCA of 2026 vocal MFCCs colored by sonic world. Modern mastering compresses coarse spectral spread, placing culturally clashing tracks such as <i>Choosin' Texas</i> (country drawl) and <i>Dracula</i> (psychedelic synth-pop) deceptively close in MFCC space.</figcaption>
</figure>

<ol>
  <li><b>Goodharting and Listener Fatigue:</b> Before we enforced global cross-section uniqueness, all 12 GPUs converged on the single mathematically best-fitting bed (<i>Hate That I Made You Love Me</i>) and reused the same three peak phrases across four sections. Even with uniqueness constraints, an acoustic score has no model of dramatic pacing or why withholding a year's biggest hook until the Final Chorus creates payoff.</li>
  <li><b>The MFCC Timbre Paradox (Spectral Envelope vs. Cultural Semiotics):</b> As Table 1 and Figure 3(b) show, 2026 tracks actually exhibit <i>smaller</i> pairwise vocal MFCC distances (0.170) than 2009 tracks (0.222). Consequently, MFCC similarity rated <i>Choosin' Texas</i> and <i>Dracula</i> as compatible neighbors, whereas human listeners rejected the transition immediately. Genre identity lives in accent, vowel articulation, vibrato, rhythmic swing, and shared cultural memory, all of which are orthogonal to 20-band cepstral averages.</li>
  <li><b>Semantic and Emotional Arc:</b> Acoustic tensors cannot distinguish a coherent emotional progression from syntactic gibberish. Compare two transitions with nearly identical harmonic scores:</li>
</ol>

<div class="quote-box">
  <b>Coherent narrative arc (human-curated Verse 2):</b> "I hate that I made you love me" &rarr; "What do I do? I can't love you anymore" &rarr; "How can we go back to being friends?"<br>
  <b>High-chroma acoustic match (12-GPU raw output):</b> "He's choosing Texas, I can tell" &rarr; "No distractions, only tunnel vision."
</div>

<ol start="4">
  <li><b>Negative Space, Tension, and Release:</b> Greedy compatibility objectives reward continuous, densely matched audio. Yet human ears rely on deliberate subtractions (dropping drums for two beats before a chorus impact, or thinning a bridge to half-time) to perceive lift. Negative space reduces local fit scores while driving macro-level excitement.</li>
</ol>

<h2>6. Hybrid Architecture: GPU Search, Surgical Inpainting, and Human Taste</h2>
<p>
  Our findings rule out two extremes. Pure DSP crossfading leaves audible seams between mismatched 2026 sonic worlds, while full-track generative audio-to-audio models (such as commercial cover tools) either trigger copyright upload blocks or overwrite recognizable real artists with generic synthetic voices.
</p>
<p>
  We resolved this trade-off with a three-layer architecture (Figure 4b):
</p>
<ol>
  <li><b>12-GPU Combinatorial Search for Global Feasibility:</b> GPUs solve the high-dimensional search problems humans are slow at, including master key/BPM optimization (D major at 122.0 BPM), exact CTC word-boundary clamping, bar-phase chord discovery across 1.26 billion states, and spectral mud avoidance.</li>
  <li><b>Surgical ACE-Step 1.5 Repainting on L40S GPUs:</b> Rather than regenerating full tracks, we deployed open-weight <b>ACE-Step 1.5</b> (<code>acestep-v15-turbo</code>) on Modal L40S using 26-second context windows centered on each 3 to 5 second section boundary (<code>task_type="repaint"</code>, <code>chunk_mask_mode="explicit"</code>, 8 diffusion steps, <b>0.34 s</b> diffusion per seam). The model hears 10 seconds of the outgoing song and 10 seconds of the incoming song, generates a tempo- and key-locked drum fill, bass glide, and riser across the boundary, and splices only the transition window back with RMS matching and equal-power Hann crossfades. Every vocal hook outside the seam remains <b>100% bit-exact original studio audio</b>.</li>
  <li><b>Interactive Human Taste in a Live Web DAW:</b> Our custom WebAudio Mashup Studio renders live Rubber Band clips, displays glowing violet overlays over every ACE-Step transition seam, allows locking human-approved pockets (such as Verse 1), and supports zero-glitch live A/B switching between the GPU-glued master and raw stems.</li>
</ol>

<figure>
  <img src="{f4}" alt="12-GPU Search Results and ACE-Step 1.5 Surgical Seam Timeline">
  <figcaption><b>Figure 4.</b> (a) Full-song joint objective scores across 12 parallel NVIDIA L40S GPUs (104.9M combinations per GPU in 6.3 to 7.3 s; 1.26B total), with GPU 04 achieving the global optimum (247.08). (b) Resulting 153-second master timeline showing 6 distinct backbone beds, locked human-curated Verse 1, 100% bit-exact real 2026 vocals (green), and 6 surgical ACE-Step 1.5 GPU transition repaints (violet, S0 to S5, 0.34 s diffusion each).</figcaption>
</figure>

<h2>7. Conclusion</h2>
<p>
  Modern pop music did not become less musical between 2009 and 2026, but it became measurably more hostile to single-grid megamix alignment. A 4x expansion of the 92 to 115 BPM tempo dead zone, a 415 Hz darker instrumental tilt into vocal lower-mids, a 48-second drop in average track length, and a shift from club imperatives to conversational storytelling compound directly against automated stitching.
</p>
<p>
  Even 1.26 billion GPU evaluations cannot bridge the final gap alone, because musical taste integrates harmonic physics with genre semiotics, lyrical narrative, listener fatigue, and negative space. The most effective architecture does not try to automate taste away. It pairs massive parallel GPU search for exact physical alignment with surgical generative inpainting at section boundaries, while keeping human judgment in direct control of story, vibe, and emotional release.
</p>

<h2>References</h2>
<ol class="refs">
  <li><b>BS-RoFormer:</b> Lu, W., et al. "Music Source Separation with Band-Split RoPE Transformer." <i>IEEE ICASSP</i>, 2024. Checkpoint: <code>model_bs_roformer_ep_317_sdr_12.9755.ckpt</code>.</li>
  <li><b>HTDemucs:</b> Rouard, S., Massa, F., and Defossez, A. "Hybrid Transformers for Music Source Separation." <i>IEEE ICASSP</i>, 2023.</li>
  <li><b>Beat This!:</b> Foscarin, F., Schluter, J., and Widmer, G. "Beat This! Accurate Beat Tracking Without DBN Postprocessing." <i>ISMIR</i>, 2024.</li>
  <li><b>Whisper &amp; CTC Alignment:</b> Radford, A., et al. "Robust Speech Recognition via Large-Scale Weak Supervision" (OpenAI Whisper large-v3), paired with <code>torchaudio</code> <code>WAV2VEC2_ASR_LARGE_LV60K_960H</code> CTC forced alignment.</li>
  <li><b>ACE-Step 1.5:</b> ACE Studio and StepFun. "ACE-Step 1.5: Open-Source Music Foundation Model with Explicit Temporal Repainting." GitHub: <code>ACE-Step/ACE-Step-1.5</code>, 2026.</li>
  <li><b>Rubber Band Library:</b> Breakfast Quay. "Rubber Band Audio Time Stretcher and Pitch Shifter (R3 Finer Engine)."</li>
  <li><b>Reference Benchmark:</b> DJ Earworm (Jordan Roseman). <i>United State of Pop 2009 (Blame It on the Pop)</i>, 2009.</li>
</ol>

</body>
</html>
"""
    assert_zero_em_dashes(html, "HTML paper")
    return html


def build_clean_markdown() -> str:
    md = """# Why 2026 Pop Resists the Megamix: Structural Fragmentation, Psychoacoustic Failure Modes, and the Limits of Mathematical Taste

**Author:** Ahnaf Ahsan · **Formal PDF:** [`paper/MashLab_2026_Paper.pdf`](paper/MashLab_2026_Paper.pdf)

> This Markdown version mirrors the formal PDF paper ([`paper/MashLab_2026_Paper.pdf`](paper/MashLab_2026_Paper.pdf)) with embedded 300 DPI empirical figures computed directly from all 50 separated tracks (25 from 2009, 25 from 2026).

---

## Abstract

We built an end-to-end audio decomposition, combinatorial optimization, and generative transition system (**MashLab**) to reverse-engineer DJ Earworm's *United State of Pop 2009* and construct an equivalent 25-song year-end megamix for 2026. We separated and word-aligned 50 commercial tracks on cloud NVIDIA L40S GPUs, evaluated **1,258,291,200** full-song arrangements across 12 parallel L40S GPUs, and deployed open-weight diffusion repainting (**ACE-Step 1.5**) to bridge section transitions without altering real artist vocals.

Direct measurement across both cohorts refutes common intuitions and explains why modern pop is structurally harder to align than the 2009 to 2015 era:

1. **Musical key is not the bottleneck.** The 2026 cohort is *more* harmonically clustered than 2009 (`2.24 st` vs. `2.48 st` optimal mean shift; `64%` vs. `56%` within `2 st`).
2. **The 92 to 115 BPM Tempo Dead Zone quadrupled.** In 2009, only `8%` (2/25) of tracks fell in 92 to 115 BPM. In 2026, **`32%` (8/25)** sit in this un-foldable zone, raising minimum mean time-stretch distortion by **+22.4%** (`12.21%` to `14.94%`).
3. **2026 production is 415 Hz darker and 47.8 seconds shorter.** Instrumental spectral centroid fell from `2,050 Hz` (2009) to `1,635 Hz` (2026), pushing backing tracks into lower-midrange vocal collision (`250 to 600 Hz`), while mean track length shrank `-19.6%` (`243.8 s` to `196.0 s`), eliminating clean intros and isolated breaks.
4. **Purely acoustic metrics hit a hard Proxy-Objective Gap on taste.** Even 1.26 billion GPU evaluations fail across listener fatigue, cultural genre semiotics, lyrical narrative coherence, and negative space.

---

## 1. Empirical Comparison: 2009 vs. 2026

| Measured Property | 2009 Cohort (N=25) | 2026 Cohort (N=25) | Observed Mixing Impact |
| :--- | :---: | :---: | :--- |
| **Mean Track Duration** | **243.8 s** (4:04) | **196.0 s** (3:16) | **-47.8 s (-19.6%)**; fewer clean intros & breaks |
| **Tracks in 118 to 134 BPM Pop Grid** | **40.0%** (10/25) | **32.0%** (8/25) | Smaller natural dance-pop backbone pool |
| **Tracks in 92 to 115 BPM Dead Zone** | **8.0%** (2/25) | **32.0%** (8/25) | **4x increase** in un-foldable tempos |
| **Octave-Folded BPM Std. Dev.** | **20.6 BPM** | **24.1 BPM** | **+17.0% wider** effective tempo scatter |
| **Minimum Mean Time-Stretch Floor** | **12.21%** (@132 BPM) | **14.94%** (@123 BPM) | **+22.4% more** unavoidable stretch distortion |
| **Optimal Key Mean |Shift|** | **2.48 st** (56% <=2 st) | **2.24 st** (64% <=2 st) | Key dispersion is *not* what makes 2026 harder |
| **Instrumental Spectral Centroid** | **2,050 Hz** | **1,635 Hz** | **-415 Hz darker**; crowds vocal lower-mids |
| **Vocal Spectral Centroid** | **2,853 Hz** | **2,550 Hz** | **-303 Hz darker**; warmer vocals mask faster |
| **Vocal Pairwise MFCC Distance** | `0.2221` (p90: 0.422) | `0.1701` (p90: 0.307) | Coarse timbre looks closer than ears perceive |
| **Chroma Entropy / Beat Pulse** | `3.561 bits` / `0.788` | `3.559 bits` / `0.799` | Chord complexity & grid tightness unchanged |

---

## 2. Why 2026 Songs Are Harder to Align Than 2009 to 2015

### 2.1 The 92 to 115 BPM Tempo Dead Zone

![Figure 1: Tempo Dead Zone and Stretch Floor](figures/fig1_tempo_dead_zone.png)

In 2009 (and through the 2012 to 2015 EDM-pop boom), the chart split cleanly into a `119 to 132 BPM` club cluster (10 tracks) and an exact half-time cluster (`67.5 to 81 BPM`, 7 tracks), leaving only 2 tracks in `92 to 115 BPM`. Decoding DJ Earworm's actual 2009 vocal cues confirms his median vocal time-stretch was just **3.2%** and median pitch shift was **1.0 semitone**. In 2026, **8 of 25 tracks (32%)** crowd into `92 to 115 BPM`, where neither half-time folding nor 1x stretching works cleanly without rhythmic whiplash.

### 2.2 Darker Spectral Balance (-415 Hz) and Streaming Compression (-47.8 s)

![Figure 2: Spectral Centroid Shift and Track Duration Compression](figures/fig2_spectral_and_duration.png)

Modern 2026 instrumentals sit **415 Hz darker** (`1,635 Hz` vs. `2,050 Hz`), colliding directly with chest vocals in the `250 to 600 Hz` band. This also exposed a DSP trap in Rubber Band R3: cepstral `--formant` preservation introduces hollow throat coloration on small `1 to 3 st` shifts. Moving Master Key to **D major at 122.0 BPM**, switching to `--fine --pitch-hq` without `--formant` below `4 st`, and adding zero-phase RBJ vocal polish EQ (`90 Hz` HPF, `-2.5 dB @ 420 Hz`, `+1.5 dB @ 2.8 kHz`, `+2.4 dB @ 5.2 kHz`) restored open chest warmth.

Meanwhile, average song duration shrank by **47.8 seconds** (`243.8 s` to `196.0 s`), removing clean 8-bar intros and layering continuous reverb tails and adlibs across phrase boundaries. Eliminating syllable bleed required CTC word-boundary clamping (`tight_bounds`) and automated RMS auditing to discard quiet outro whispers (such as *The Fate of Ophelia* at `3:37`, `-6.6 dB` below her chorus).

---

## 3. Why Mathematical Optimization Still Fails on Taste

![Figure 3: Key Transposition Cost and Vocal Timbre PCA Paradox](figures/fig3_key_vs_timbre_paradox.png)

Even after evaluating **1,258,291,200** full-song arrangements across **12 NVIDIA L40S GPUs** optimizing beat-by-beat 12-bin chroma lock across 4 bar phases, 24-band spectral carving, onset groove cross-correlation, MFCC timbre continuity, and melodic voice-leading, four dimensions of taste remained outside the proxy objective:

1. **Goodharting & Listener Fatigue:** Independent per-section optimization converged on a single top bed (*Hate That I Made You Love Me*) and repeated the same peak phrases across four sections. Acoustic objectives have no concept of dramatic reveal or listener fatigue.
2. **The MFCC Timbre Paradox:** Because modern mastering compresses broad EQ spread, 2026 tracks show *smaller* pairwise MFCC distances (`0.170` vs. `0.222`), placing *Choosin' Texas* (country drawl) and *Dracula* (psychedelic falsetto) deceptively close in MFCC space even though they clash instantly by ear.
3. **Semantic Narrative Coherence:** Acoustic tensors cannot tell the difference between a devastating coherent breakup story (*"I hate that I made you love me"* -> *"What do I do? I can't love you anymore"* -> *"How can we go back to being friends?"*) and semantic gibberish (*"He's choosing Texas, I can tell"* -> *"No distractions, only tunnel vision"*).
4. **Negative Space & Tension-Release:** Deliberate subtractions (2-beat drum drops before choruses, half-time bridges) lower local fit scores while creating macro-level emotional lift.

---

## 4. Hybrid Division of Labor: 12-GPU Search + Surgical ACE-Step 1.5 + Human DAW

![Figure 4: 12-GPU Search Results and ACE-Step 1.5 Surgical Seam Timeline](figures/fig4_gpu_and_seams.png)

Our final system divides labor cleanly across three layers:

1. **12x L40S Combinatorial Search:** Solves global key/BPM feasibility (`D major @ 122 BPM`), CTC word-boundary clamping, bar-phase chord alignment across 1.26 billion states, and spectral mud avoidance (~7s compute per GPU).
2. **Surgical ACE-Step 1.5 Seam Repainting:** Uses 26-second context windows and explicit 3 to 5 second transition masks (`0.34 s` diffusion per seam on L40S) to generate seamless drum fills, bass glides, and synth risers across boundaries while keeping every real 2026 artist vocal **100% bit-exact**.
3. **Human Taste in the Web Mashup Studio (`:8802`):** Owns sonic-world grouping, lyrical story arc, locked pockets (Verse 1), and instant A/B listening between the GPU-glued master and raw stems.

---

*For the full formatted academic document with numbered equations, formal tables, and references, download [`paper/MashLab_2026_Paper.pdf`](paper/MashLab_2026_Paper.pdf).*
"""
    assert_zero_em_dashes(md, "PAPER.md")
    return md


def main() -> None:
    html = build_html()
    html_path = PAPER_DIR / "MashLab_2026_Paper.html"
    pdf_path = PAPER_DIR / "MashLab_2026_Paper.pdf"
    html_path.write_text(html, encoding="utf-8")

    md = build_clean_markdown()
    (ROOT / "PAPER.md").write_text(md, encoding="utf-8")

    # Compile HTML -> crisp formal PDF via headless Chrome
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--print-to-pdf={pdf_path}",
        "--no-pdf-header-footer",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True)
    # Remove intermediate HTML so only clean PDF stays in paper/
    html_path.unlink(missing_ok=True)
    print(f"Built formal PDF (ZERO em dashes verified): {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
