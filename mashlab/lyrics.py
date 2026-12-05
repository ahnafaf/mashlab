"""Canonical lyric tokenization, global Needleman-Wunsch lyric alignment,
and cross-song lyric search index (used by both the decoder and 2026 Studio).
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .project import Project

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "to", "of", "in", "on", "at", "for", "with",
    "is", "it", "be", "am", "are", "was", "were", "im", "youre", "its", "thats", "i",
    "you", "me", "my", "we", "us", "so", "oh", "ooh", "yeah", "uh", "na", "la", "da",
    "do", "dont", "just", "like", "that", "this", "no", "not", "all", "got", "get",
    "your", "cause", "see", "now", "out", "when", "how", "what", "they", "from", "have",
    "will", "can", "cant", "wanna", "gonna", "been", "more", "here", "there", "come",
    "make", "take", "never", "ever", "one", "two", "too", "only", "then", "than", "into",
    "over", "about", "around", "right", "well", "really", "think", "could", "would",
    "should", "say", "said", "tell", "let", "look", "even", "still", "way", "gotta",
    "aint", "she", "her", "his", "him", "them", "their", "our", "who", "why", "where",
    "did", "didnt", "does", "had", "has", "being", "much", "very", "also", "some", "any",
    "every", "know", "want", "need", "back", "ive", "ill", "id", "youll", "youve", "weve",
    "theyre", "hes", "shes", "wont", "wouldnt", "couldnt", "off", "put", "keep", "give",
    "going", "doing", "try", "trying", "trying", "thing", "things", "something", "nothing",
    "everything", "someone", "always", "again", "before", "after", "through", "while",
    "because", "if", "as", "by", "up", "ya", "yo", "hey", "ay", "ayy", "yea", "nah",
}


def tokenize(text: str) -> list[str]:
    t = text.lower().replace("’", "'").replace("‘", "'").replace("-", " ")
    return [w.replace("'", "") for w in re.findall(r"[a-z0-9']+", t) if w.replace("'", "")]


def load_scribe_words(path: Path) -> list[dict]:
    """Parse ElevenLabs Scribe JSON into normalized token dicts with proportional timestamps."""
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: list[dict] = []
    for w in data.get("words", []):
        if w.get("type", "word") != "word":
            continue
        ts = tokenize(w.get("text", ""))
        if not ts:
            continue
        s, e = float(w["start"]), float(w["end"])
        d = max(0.0, e - s) / len(ts)
        for k, tok in enumerate(ts):
            out.append(
                {
                    "tok": tok,
                    "s": s + k * d,
                    "e": s + (k + 1) * d,
                    "text": w["text"],
                    "speaker": w.get("speaker_id", ""),
                }
            )
    return out


def parse_reference_lyrics(path: Path) -> tuple[list[dict], list[dict]]:
    """Parse [Section] lyric sheet into word list and line list."""
    words, lines = [], []
    section = "Intro"
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        m = re.match(r"\[(.+)\]", raw)
        if m:
            section = m.group(1)
            continue
        if not raw:
            continue
        li = len(lines)
        lines.append({"section": section, "text": raw})
        for tok in tokenize(raw):
            words.append({"tok": tok, "line": li, "section": section})
    return words, lines


def _token_sim(a: str, b: str) -> float:
    if a == b:
        return 2.0
    # Close phonetic / suffix variants (e.g., rockin/rocking, wanna/want)
    if len(a) >= 4 and len(b) >= 4 and (a.startswith(b[:4]) or b.startswith(a[:4])):
        if abs(len(a) - len(b)) <= 2:
            return 1.0
    # Edit distance <= 1 for words >= 4 chars
    if len(a) >= 4 and len(b) >= 4 and abs(len(a) - len(b)) <= 1:
        if len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1:
            return 1.0
    return -1.0


def align_reference_to_transcript(ref: list[dict], hyp: list[dict]) -> int:
    """Global Needleman-Wunsch DP alignment (replaces greedy SequenceMatcher).

    Assigns direct timestamps to matched words and distributes unmatched gaps
    proportionally with non-zero durations.
    """
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0:
        return 0
    gap_r, gap_h = -0.7, -0.7
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag, 2=up(ref gap), 3=left(hyp gap)
    for i in range(1, n + 1):
        dp[i][0] = i * gap_r
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j * gap_h
        bt[0][j] = 3

    for i in range(1, n + 1):
        rt = ref[i - 1]["tok"]
        row_dp = dp[i]
        prev_dp = dp[i - 1]
        row_bt = bt[i]
        for j in range(1, m + 1):
            sc_diag = prev_dp[j - 1] + _token_sim(rt, hyp[j - 1]["tok"])
            sc_up = prev_dp[j] + gap_r
            sc_left = row_dp[j - 1] + gap_h
            if sc_diag >= sc_up and sc_diag >= sc_left:
                row_dp[j] = sc_diag
                row_bt[j] = 1
            elif sc_up >= sc_left:
                row_dp[j] = sc_up
                row_bt[j] = 2
            else:
                row_dp[j] = sc_left
                row_bt[j] = 3

    # Backtrack
    matched = 0
    i, j = n, m
    while i > 0 and j > 0:
        move = bt[i][j]
        if move == 1:
            if _token_sim(ref[i - 1]["tok"], hyp[j - 1]["tok"]) > 0:
                ref[i - 1]["s"] = hyp[j - 1]["s"]
                ref[i - 1]["e"] = hyp[j - 1]["e"]
                matched += 1
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1

    # Interpolate unmatched spans with proportional non-zero durations
    anchored = [k for k, w in enumerate(ref) if "s" in w]
    if not anchored:
        return 0
    # Leading gap
    first = anchored[0]
    if first > 0:
        t_end = ref[first]["s"]
        step = min(0.25, t_end / max(1, first))
        for k in range(first):
            ref[k]["s"] = max(0.0, t_end - (first - k) * step)
            ref[k]["e"] = max(ref[k]["s"] + 0.05, t_end - (first - k - 1) * step)
            ref[k]["interp"] = True
    # Interior gaps
    for a, b in zip(anchored, anchored[1:]):
        cnt = b - a - 1
        if cnt <= 0:
            continue
        t0, t1 = ref[a]["e"], ref[b]["s"]
        span = max(0.05 * cnt, t1 - t0)
        for k in range(1, cnt + 1):
            ref[a + k]["s"] = t0 + (k - 1) * span / cnt
            ref[a + k]["e"] = t0 + k * span / cnt
            ref[a + k]["interp"] = True
    # Trailing gap
    last = anchored[-1]
    if last < n - 1:
        t0 = ref[last]["e"]
        for k in range(last + 1, n):
            ref[k]["s"] = t0 + (k - last - 1) * 0.25
            ref[k]["e"] = t0 + (k - last) * 0.25
            ref[k]["interp"] = True
    return matched


class LyricIndex:
    """Fast word & phrase index across all source tracks in a project."""

    def __init__(self, project: Project, tracks: list[str] | None = None):
        self.project = project
        self.tracks = tracks if tracks is not None else project.source_tracks()
        self.words_by_track: dict[str, list[dict]] = {}
        self.by_token: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for t in self.tracks:
            ws = load_scribe_words(project.lyrics_dir / f"{t}.json")
            self.words_by_track[t] = ws
            for idx, w in enumerate(ws):
                self.by_token[w["tok"]][t].append(idx)

    def occurrences(self, token: str) -> dict[str, list[tuple[float, float]]]:
        """Return {track: [(start_s, end_s), ...]} for every occurrence (zero truncation!)."""
        out: dict[str, list[tuple[float, float]]] = {}
        for t, idxs in self.by_token.get(token, {}).items():
            ws = self.words_by_track[t]
            out[t] = [(ws[i]["s"], ws[i]["e"]) for i in idxs]
        return out

    def search_phrase(self, query: str, context_words: int = 3, limit: int = 60) -> list[dict]:
        """Search a word or multi-word phrase across all source tracks (for 2026 Studio!)."""
        qtoks = tokenize(query)
        if not qtoks:
            return []
        hits: list[dict] = []
        first = qtoks[0]
        qlen = len(qtoks)
        for t, idxs in self.by_token.get(first, {}).items():
            ws = self.words_by_track[t]
            for i in idxs:
                if i + qlen > len(ws):
                    continue
                if all(ws[i + k]["tok"] == qtoks[k] for k in range(qlen)):
                    c0 = max(0, i - context_words)
                    c1 = min(len(ws), i + qlen + context_words)
                    snippet = " ".join(w["text"] for w in ws[c0:c1])
                    hits.append(
                        {
                            "track": t,
                            "start": round(ws[i]["s"], 3),
                            "end": round(ws[i + qlen - 1]["e"], 3),
                            "matched": " ".join(w["text"] for w in ws[i : i + qlen]),
                            "context": snippet,
                        }
                    )
                    if len(hits) >= limit:
                        return hits
        return hits

    def shared_themes(self, min_songs: int = 3, top_k: int = 40) -> list[dict]:
        """Discover recurring thematic words & 2-word hooks across the song pool.

        This is how DJ Earworm builds a narrative thread for United State of Pop:
        finding words/phrases shared by many hits of the year.
        """
        word_songs: dict[str, set[str]] = defaultdict(set)
        bigram_songs: dict[str, set[str]] = defaultdict(set)
        for t, ws in self.words_by_track.items():
            toks = [w["tok"] for w in ws]
            for tok in toks:
                if len(tok) >= 3 and tok not in STOPWORDS:
                    word_songs[tok].add(t)
            for a, b in zip(toks, toks[1:]):
                if a not in STOPWORDS or b not in STOPWORDS:
                    if len(a) >= 2 and len(b) >= 2:
                        bigram_songs[f"{a} {b}"].add(t)

        themes = []
        for phrase, songs in bigram_songs.items():
            if len(songs) >= min_songs:
                themes.append({"phrase": phrase, "kind": "bigram", "n_songs": len(songs), "songs": sorted(songs)})
        for word, songs in word_songs.items():
            if len(songs) >= min_songs + 1:
                themes.append({"phrase": word, "kind": "word", "n_songs": len(songs), "songs": sorted(songs)})
        themes.sort(key=lambda x: (-x["n_songs"], x["kind"] != "bigram", x["phrase"]))
        return themes[:top_k]

    def words_in_span(self, track: str, t0: float, t1: float, margin: float = 0.1) -> str:
        ws = self.words_by_track.get(track, [])
        return " ".join(w["text"] for w in ws if w["e"] > t0 - margin and w["s"] < t1 + margin)
