"""Checks done by code, not by a model.

A 3-4B reviewer gives 5/5 to almost anything. These checks catch the faults small
writers make most (repeated sentences, grouped illustrations, unknown speakers) and
cap the matching review score, whatever the reviewer said.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from historia.schemas import Chapter, DialogueBlock, HeroSheet, IllustrationBlock, NarrationBlock, StoryBible
from historia.metrics import sentences
from historia.prompts import level_target


@dataclass
class Problem:
    criterion: str
    agent: str
    message: str
    max_score: int = 3


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return re.sub(r"[^a-z0-9 ]", "", "".join(c for c in text if not unicodedata.combining(c))).strip()


def known_names(hero: HeroSheet, bible: StoryBible) -> set[str]:
    names = {hero.first_name} | {p.name for p in hero.close_people} | {c.name for c in bible.characters}
    words = {w for n in names for w in re.findall(r"\w+", n)}
    return {_norm(w) for w in words | names if len(w) > 2}


def check(chapter: Chapter, hero: HeroSheet, bible: StoryBible) -> list[Problem]:
    problems: list[Problem] = []
    texts = [b.text for b in chapter.blocks if isinstance(b, (NarrationBlock, DialogueBlock))]
    counts = Counter(_norm(s) for t in texts for s in sentences(t) if len(_norm(s).split()) >= 3)
    repeated = [s for s, n in counts.items() if n >= 2]
    if repeated:
        problems.append(Problem("desire_to_read", "writer",
                                f"Phrases répétées mot pour mot : {', '.join(repr(s) for s in repeated[:5])}. "
                                "Chaque phrase doit faire avancer l'histoire."))
    grouped = any(isinstance(a, IllustrationBlock) and isinstance(b, IllustrationBlock)
                  for a, b in zip(chapter.blocks, chapter.blocks[1:]))
    if grouped:
        problems.append(Problem("hero_and_style", "writer",
                                "Plusieurs illustrations se suivent. Place chaque illustration juste après "
                                "le passage qu'elle montre, réparties dans le chapitre."))
    names = known_names(hero, bible)
    unknown = sorted({b.speaker for b in chapter.blocks if isinstance(b, DialogueBlock)
                      and not any(_norm(w) in names for w in re.findall(r"\w+", b.speaker))})
    if unknown:
        problems.append(Problem("story_coherence", "writer",
                                f"Personnages inconnus dans les dialogues : {', '.join(unknown)}. "
                                f"Utilise les vrais noms (le héros s'appelle {hero.first_name})."))
    low, high = level_target(hero, chapter.request.feedback)["words"]
    n = chapter.metrics.words if chapter.metrics else 0
    if n < low * 0.9:
        problems.append(Problem("reading_level", "writer",
                                f"Le chapitre fait {n} mots, il en faut au moins {low}. Ajoute des détails "
                                "concrets et des répliques, sans ajouter d'événement."))
    elif n > high * 1.15:
        problems.append(Problem("reading_level", "adapter",
                                f"Le chapitre fait {n} mots, {high} au plus pour cet enfant. Raccourcis.",
                                max_score=4))
    last = next((b for b in reversed(chapter.blocks) if isinstance(b, NarrationBlock)), None)
    if last and _norm(chapter.cliffhanger) and _norm(chapter.cliffhanger) in _norm(last.text):
        problems.append(Problem("desire_to_read", "writer",
                                "Le suspense final est déjà écrit dans le dernier paragraphe : ne le répète pas.",
                                max_score=4))
    return problems
