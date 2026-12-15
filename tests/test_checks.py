"""The first real local chapter (14 Dec, qwen3:4b): the 3B reviewer gave it 5/5 everywhere."""

import json
from pathlib import Path

from historia.checks import check
from historia.metrics import measure
from historia.graph import build_review
from historia.prompts import CRITERION_WEIGHTS, RawReview, RawScore
from historia.schemas import (Chapter, ChapterRequest, Choice, DialogueBlock, HeroSheet,
                              IllustrationBlock, NarrationBlock, StoryBible)

STORY = Path(__file__).resolve().parents[1] / "data" / "stories" / "leo"
HERO = HeroSheet.model_validate_json((STORY / "hero.json").read_text(encoding="utf-8"))
BIBLE = StoryBible.model_validate_json((STORY / "bible.json").read_text(encoding="utf-8"))
REQUEST = ChapterRequest.model_validate_json((STORY / "chapters/04/request.json").read_text(encoding="utf-8"))


def first_local_chapter() -> Chapter:
    n = lambda t: NarrationBlock(text=t)
    h = lambda t: DialogueBlock(speaker="hero", is_hero=True, text=t)
    i = lambda k, t: IllustrationBlock(id=f"ill_{k}", scene=t, characters=["Léo"])
    chapter = Chapter(
        story_id="leo", chapter_number=4, request=REQUEST, title="La lumière bleue",
        hook="La lumière bleue brille comme une étoile, mais elle ne s'éteint pas.",
        blocks=[n("Léo et Tom descendent par la trappe. Moustache suit. Ses yeux brillent. L'épée de Léo tremble."),
                h("Qu'est-ce ?"),
                n("Moustache montre la lumière avec la tête. Son museau frémit. L'épée de Léo tremble."),
                h("C'est une étoile ?"),
                n("Moustache montre la lumière avec la tête. L'air sent le bois."),
                h("C'est une étoile ?"),
                i(1, "Léo et Tom descendent."), i(2, "Moustache gratte la porte."), i(3, "La lumière bleue."),
                n("Le chapitre se termine ici. La lumière bleue brille toujours. Qui a mis cette lumière ?")],
        cliffhanger="La lumière bleue brille toujours. Qui a mis cette lumière ?",
        next_choices=[Choice(id=1, text="Aller voir la lumière bleue"), Choice(id=2, text="Revenir au château")])
    chapter.metrics = measure(chapter, "CP")
    return chapter


def test_code_finds_what_the_small_reviewer_missed():
    problems = check(first_local_chapter(), HERO, BIBLE)
    found = " ".join(p.message for p in problems)
    assert "répétées" in found and "illustrations se suivent" in found
    assert "hero" in found  # unknown speaker
    assert "suspense final" in found
    assert "il en faut au moins" in found  # 167 words, 200 needed for a CP child who found it too hard


def test_problems_cap_a_perfect_review():
    raw = RawReview(summary="parfait", scores=[RawScore(criterion=c, score=5, remark="bien", target_agent=None)
                                               for c in CRITERION_WEIGHTS])
    review = build_review(raw, "llama3.2:3b", check(first_local_chapter(), HERO, BIBLE))
    assert not review.passed
    by = {s.criterion: s for s in review.scores}
    assert by["desire_to_read"].score == 3 and by["desire_to_read"].target_agents == ["writer"]
    assert by["reading_level"].score == 3  # too short
    assert by["age_appropriate"].score == 5


def test_clean_chapter_has_no_problem():
    from tests.fakes import draft
    from historia.graph import to_chapter
    from tests.fakes import PLAN
    problems = check(to_chapter(REQUEST, PLAN, draft(), "CP", 1), HERO, BIBLE)
    assert [p.criterion for p in problems] == ["reading_level"]  # the fake chapter is only too short
