"""Reading-level measures, computed by code (no AI).

Rare words use Manulex (Lété et al., CC BY-NC-SA 3.0): frequencies per million words
in school books, by grade. Download it with scripts/download_manulex.sh (not committed).
Without the file, rare_word_ratio stays None.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from historia.schemas import Chapter, DialogueBlock, NarrationBlock, ReadingMetrics

WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+(?:['’-][A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+)*")
SENTENCE_RE = re.compile(r"[^.!?…]+[.!?…]+|[^.!?…]+$")
VOWEL_GROUP_RE = re.compile(r"[aeiouyàâäéèêëîïôöùûüÿœæ]+", re.IGNORECASE)

LEXICON_DIR = Path(__file__).resolve().parents[2] / "data" / "lexicons"
MANULEX_XLS = Path(os.getenv("MANULEX_PATH", LEXICON_DIR / "Manulex.xls"))
MANULEX_CACHE = LEXICON_DIR / "manulex_wordforms.tsv"  # built from the XLS on first use

# Manulex columns (sheet WORDFORMS): U = estimated frequency per million words.
# G1 = CP, G2 = CE1, G3-5 = CE2 to CM2.
GRADE_COLUMN = {"CP": 0, "CE1": 1, "CE2": 2, "CM1": 2, "CM2": 2}
_XLS_U_COLUMNS = (5, 9, 13)

# A word is rare below this frequency (per million) in the child's grade list.
RARE_FREQ_PER_MILLION = float(os.getenv("RARE_FREQ_PER_MILLION", "10"))


def words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def sentences(text: str) -> list[str]:
    return [s for s in (m.strip() for m in SENTENCE_RE.findall(text)) if words(s)]


def syllables(word: str) -> int:
    """Rough French syllable count: vowel groups, minus a silent final -e/-es/-ent."""
    w = word.lower()
    count = len(VOWEL_GROUP_RE.findall(w))
    if count > 1 and re.search(r"[^aeiouy](e|es|ent)$", w):
        count -= 1
    return max(count, 1)


def _build_cache() -> None:
    import xlrd  # only needed once, to convert the XLS

    sheet = xlrd.open_workbook(str(MANULEX_XLS), on_demand=True).sheet_by_name("WORDFORMS")
    best: dict[str, list[float]] = {}
    for r in range(1, sheet.nrows):
        row = sheet.row_values(r)
        word = str(row[0]).strip().lower()
        if not word:
            continue
        freqs = [float(row[c]) if row[c] != "" else 0.0 for c in _XLS_U_COLUMNS]
        old = best.get(word)
        # A form can appear several times (one line per part of speech): add them up.
        best[word] = [a + b for a, b in zip(old, freqs)] if old else freqs
    with MANULEX_CACHE.open("w", encoding="utf-8") as f:
        for word, freqs in best.items():
            f.write(word + "\t" + "\t".join(f"{x:.3f}" for x in freqs) + "\n")


@lru_cache(maxsize=1)
def manulex() -> dict[str, tuple[float, float, float]] | None:
    """word form -> (CP, CE1, CE2-CM2) frequency per million, or None without the lexicon."""
    if not MANULEX_CACHE.exists():
        if not MANULEX_XLS.exists():
            return None
        _build_cache()
    lexicon: dict[str, tuple[float, float, float]] = {}
    with MANULEX_CACHE.open(encoding="utf-8") as f:
        for line in f:
            word, *freqs = line.rstrip("\n").split("\t")
            lexicon[word] = tuple(float(x) for x in freqs)
    return lexicon


def _variants(word: str) -> list[str]:
    """Manulex has "l'arbre" as "arbre": strip elided articles and split hyphens."""
    w = word.lower().replace("’", "'")
    if "'" in w:
        w = w.split("'")[-1]
    return [w] + (w.split("-") if "-" in w else [])


def is_rare(word: str, lexicon: dict[str, tuple[float, float, float]], grade: str,
            names: frozenset[str] = frozenset()) -> bool | None:
    """True if rare for this grade, False if common, None for a proper name (not counted)."""
    if word.lower() in names:
        return None
    col = GRADE_COLUMN.get(grade, 0)
    for variant in _variants(word):
        if variant in lexicon:
            return lexicon[variant][col] < RARE_FREQ_PER_MILLION
    if word[:1].isupper():
        return None  # unknown capitalised word: a name (Léo, Dupuis), not a hard word
    return True


def rare_words(text: str, grade: str = "CP", names: frozenset[str] = frozenset()) -> list[str]:
    """The rare words of a text, for debugging and for the reviewer's remarks."""
    lexicon = manulex() or {}
    return [w for w in words(text) if is_rare(w, lexicon, grade, names)]


def character_names(chapter: Chapter) -> frozenset[str]:
    """Lower-case words of every speaker and illustrated character (Léo, Tom, Reine Dupuis…)."""
    raw = [b.speaker for b in chapter.blocks if isinstance(b, DialogueBlock)]
    raw += [c for b in chapter.blocks if b.type == "illustration" for c in b.characters]
    return frozenset(w.lower() for name in raw for w in words(name) if w[:1].isupper())


def measure(chapter: Chapter, grade: str = "CP") -> ReadingMetrics:
    """grade (CP to CM2) picks the Manulex frequency list used for rare words."""
    texts: list[str] = [chapter.hook]
    hero_lines: list[str] = []
    for block in chapter.blocks:
        if isinstance(block, NarrationBlock):
            texts.append(block.text)
        elif isinstance(block, DialogueBlock):
            texts.append(block.text)
            if block.is_hero:
                hero_lines.append(block.text)
    texts.append(chapter.cliffhanger)

    all_words = [w for t in texts for w in words(t)]
    all_sentences = [s for t in texts for s in sentences(t)]
    hero_words = [w for t in hero_lines for w in words(t)]
    n = max(len(all_words), 1)

    lexicon = manulex()
    rare = None
    if lexicon is not None:
        names = character_names(chapter)
        verdicts = [is_rare(w, lexicon, grade, names) for w in all_words]
        counted = [v for v in verdicts if v is not None]
        rare = round(sum(counted) / max(len(counted), 1), 3)

    return ReadingMetrics(
        words=len(all_words),
        sentences=len(all_sentences),
        words_per_sentence=round(len(all_words) / max(len(all_sentences), 1), 2),
        syllables_per_word=round(sum(syllables(w) for w in all_words) / n, 2),
        rare_word_ratio=rare,
        child_word_ratio=round(len(hero_words) / n, 3),
        child_words_per_line=round(len(hero_words) / max(len(hero_lines), 1), 2),
    )
