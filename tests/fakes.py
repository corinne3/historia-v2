"""Fake models: answer each agent from its system prompt, with no network call."""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from historia import prompts
from historia.prompts import CRITERION_WEIGHTS, Draft, DraftBlock, RawReview, RawScore
from historia.schemas import ScenePlan

PLAN = ScenePlan(summary="Léo descend par la trappe.", beats=["trappe", "tunnel", "bruit"],
                 hook_idea="La trappe grince.", cliffhanger_idea="Une lumière bleue.",
                 next_choices=["Suivre la lumière", "Appeler Tom"], illustration_ideas=["trappe", "tunnel"])


def draft(title: str = "La trappe") -> Draft:
    return Draft(
        title=title, hook="La trappe grince.",
        blocks=[
            DraftBlock(kind="narration", speaker="", is_hero=False, text="Léo ouvre la trappe. Il fait noir.", characters=[]),
            DraftBlock(kind="dialogue", speaker="Léo", is_hero=True, text="On y va !", characters=[]),
            DraftBlock(kind="illustration", speaker="", is_hero=False, text="Léo devant la trappe.", characters=["Léo"]),
        ],
        cliffhanger="Une lumière bleue brille.", next_choices=["Suivre la lumière", "Appeler Tom"])


def review(score: int, target: str = "writer") -> RawReview:
    return RawReview(summary="ok", scores=[
        RawScore(criterion=c, score=score, remark="à revoir" if score < 5 else "bien",
                 target_agent=target if score < 5 else None) for c in CRITERION_WEIGHTS])


class FakeModel:
    """review_scores: the reviewer's score for each successive review."""

    def __init__(self, review_scores: list[int], fail_first: int = 0, target: str = "writer",
                 crash_reviewer: int = 0) -> None:
        self.target = target
        self.crash_reviewer = crash_reviewer
        self.review_scores = list(review_scores)
        self.calls: list[str] = []
        self.fail_first = fail_first

    def __call__(self, messages) -> dict:
        system = messages[0].content
        raw = AIMessage(content="{}", usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150})
        if self.fail_first > 0:
            self.fail_first -= 1
            return {"raw": raw, "parsed": None, "parsing_error": "bad json"}
        if system == prompts.PLANNER_SYSTEM:
            self.calls.append("planner")
            return {"raw": raw, "parsed": PLAN}
        if system == prompts.WRITER_SYSTEM:
            self.calls.append("writer")
            return {"raw": raw, "parsed": draft()}
        if system == prompts.ADAPTER_SYSTEM:
            self.calls.append("adapter")
            return {"raw": raw, "parsed": draft("La trappe (adaptée)")}
        if self.crash_reviewer > 0:
            self.crash_reviewer -= 1
            raise ConnectionError("Ollama is down")
        self.calls.append("reviewer")
        return {"raw": raw, "parsed": review(self.review_scores.pop(0), self.target)}

    def runnable(self) -> RunnableLambda:
        return RunnableLambda(self)
