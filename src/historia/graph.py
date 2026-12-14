"""The chapter workflow as a LangGraph graph.

    load -> planner -> writer -> adapter -> reviewer --(passed or out of rounds)--> human -> save
                ^          ^          ^         |
                +----------+----------+---------+  (back to the earliest agent the reviewer names)

The human node stops the graph (LangGraph interrupt) until someone approves the chapter,
asks for a change, or rejects it. With a persistent checkpointer the run can resume
later, from another process.
"""

from __future__ import annotations

import json
import operator
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from historia import prompts
from historia.checks import Problem, check
from historia.llm import ModelSet
from historia.metrics import measure
from historia.prompts import CRITERION_WEIGHTS, DEFAULT_TARGET, Draft, DraftBlock, RawReview
from historia.schemas import (
    Chapter,
    ChapterRequest,
    Choice,
    CostEntry,
    CriterionScore,
    DialogueBlock,
    HeroSheet,
    IllustrationBlock,
    NarrationBlock,
    Review,
    ScenePlan,
    StoryBible,
)

AGENT_ORDER = ("planner", "writer", "adapter")
MIN_AVERAGE = 4.0  # weighted average out of 5, as in v1
MIN_PER_CRITERION = 3


class State(TypedDict, total=False):
    story_dir: str
    chapter_number: int
    output_dir: str
    hero: HeroSheet
    bible: StoryBible
    request: ChapterRequest
    plan: ScenePlan
    draft: Draft
    chapter: Chapter
    review: Review
    best: Chapter | None  # best reviewed version of the current round
    iteration: int
    round_start: int  # iteration where the current round began (a parent's request starts a new one)
    remarks: dict[str, list[str]]
    restart_from: str
    human_rounds: int
    status: Literal["running", "approved", "rejected"]
    costs: Annotated[list[CostEntry], operator.add]


# Types the checkpointer may rebuild from a saved state (LangGraph refuses unknown types).
CHECKPOINT_TYPES = [HeroSheet, StoryBible, ChapterRequest, ScenePlan, Draft, Chapter, Review, CostEntry]


def serializer() -> JsonPlusSerializer:
    from historia.schemas import Feedback

    return JsonPlusSerializer(allowed_msgpack_modules=[*CHECKPOINT_TYPES, Feedback])


# --------------------------------------------------------------------------- conversions


def to_chapter(request: ChapterRequest, plan: ScenePlan, draft: Draft, grade: str,
               iteration: int) -> Chapter:
    blocks: list[Any] = []
    for b in draft.blocks:
        if b.kind == "narration":
            blocks.append(NarrationBlock(text=b.text))
        elif b.kind == "dialogue":
            blocks.append(DialogueBlock(speaker=b.speaker, is_hero=b.is_hero, text=b.text))
        else:
            n = sum(isinstance(x, IllustrationBlock) for x in blocks) + 1
            blocks.append(IllustrationBlock(id=f"ill_{n}", scene=b.text, characters=b.characters))
    chapter = Chapter(
        story_id=request.story_id,
        chapter_number=request.chapter_number,
        iteration=iteration,
        request=request,
        plan=plan,
        title=draft.title,
        hook=draft.hook,
        blocks=blocks,
        cliffhanger=draft.cliffhanger,
        next_choices=[Choice(id=i, text=t) for i, t in enumerate(draft.next_choices[:3], start=1)]
        or [Choice(id=1, text="?"), Choice(id=2, text="?")],
    )
    chapter.metrics = measure(chapter, grade)
    return chapter


def chapter_text(chapter: Chapter) -> str:
    """The chapter as the reviewer reads it: who reads each line, in order."""
    lines = [f"TITRE : {chapter.title}", f"ACCROCHE : {chapter.hook}", ""]
    for b in chapter.blocks:
        if isinstance(b, NarrationBlock):
            lines.append(f"[PARENT] {b.text}")
        elif isinstance(b, DialogueBlock):
            lines.append(f"[{'ENFANT' if b.is_hero else 'PARENT'} ({b.speaker})] {b.text}")
        else:
            lines.append(f"[ILLUSTRATION {b.id}] {b.scene}")
    lines += ["", f"SUSPENSE : {chapter.cliffhanger}", "CHOIX POUR LA SUITE :"]
    lines += [f"{c.id}. {c.text}" for c in chapter.next_choices]
    return "\n".join(lines)


def reviewer_prompt(hero: HeroSheet, bible: StoryBible, request: ChapterRequest,
                    chapter: Chapter, problems: list[Problem] | None = None) -> str:
    feedback = request.feedback.value if request.feedback else "aucun"
    found = "\n".join(f"- {p.message}" for p in problems or []) or "aucun"
    return (f"<fiche_heros>\n{hero.model_dump_json(indent=2)}\n</fiche_heros>\n\n"
            f"<bible>\n{bible.model_dump_json(indent=2)}\n</bible>\n\n"
            f"Chapitre {request.chapter_number} sur {bible.season_length}.\n"
            f"Choix de l'enfant : {request.choice_text or 'aucun'}. "
            f"Idée libre : {request.free_idea or 'aucune'}.\n"
            f"Avis sur la lettre précédente : {feedback}.\n\n"
            f"<mesures>\n{chapter.metrics.model_dump_json(indent=2)}\n</mesures>\n\n"
            f"<problemes_detectes_par_le_code>\n{found}\n</problemes_detectes_par_le_code>\n\n"
            f"<chapitre>\n{chapter_text(chapter)}\n</chapitre>")


def build_review(raw: RawReview, model: str, problems: list[Problem] | None = None) -> Review:
    """Scores from the model, capped by the problems found by code; average and verdict by code."""
    by_criterion = {s.criterion: s for s in raw.scores}
    caps: dict[str, list[Problem]] = {}
    for p in problems or []:
        caps.setdefault(p.criterion, []).append(p)
    missing = [c for c in CRITERION_WEIGHTS if c not in by_criterion]
    if missing:
        raise ValueError(f"Reviewer forgot criteria: {missing}")
    scores = []
    for criterion, weight in CRITERION_WEIGHTS.items():
        s = by_criterion[criterion]
        score = max(1, min(5, s.score))
        remark = s.remark
        target = (s.target_agent or DEFAULT_TARGET[criterion]) if score < 5 else None
        for p in caps.get(criterion, []):
            if score > p.max_score:
                score, target = p.max_score, p.agent
            remark = f"{remark} [Code] {p.message}"
        scores.append(CriterionScore(criterion=criterion, score=score, weight=weight,
                                     remark=remark, target_agents=[target] if target else []))
    average = sum(s.score * s.weight for s in scores) / sum(s.weight for s in scores)
    passed = average >= MIN_AVERAGE and all(s.score >= MIN_PER_CRITERION for s in scores)
    return Review(reviewer_model=model, scores=scores, weighted_average=round(average, 2),
                  passed=passed, summary=raw.summary)


# --------------------------------------------------------------------------- graph


def build_graph(models: ModelSet, max_iterations: int = 3, checkpointer: Any = None):
    """max_iterations counts reviewed versions: 3 means at most 2 corrections."""

    def load(state: State) -> dict:
        story_dir = Path(state["story_dir"])
        n = state["chapter_number"]
        hero = HeroSheet.model_validate_json((story_dir / "hero.json").read_text(encoding="utf-8"))
        bible_path = story_dir / "bible.json"
        bible = (StoryBible.model_validate_json(bible_path.read_text(encoding="utf-8"))
                 if bible_path.exists() else StoryBible(story_id=hero.story_id))
        request = state.get("request") or ChapterRequest.model_validate_json(
            (story_dir / "chapters" / f"{n:02d}" / "request.json").read_text(encoding="utf-8"))
        return {"hero": hero, "bible": bible, "request": request, "iteration": 1,
                "remarks": {}, "human_rounds": 0, "status": "running"}

    def planner(state: State, config: RunnableConfig) -> dict:
        user = (prompts.context_block(state["hero"], state["bible"], state["request"])
                + f"\n\nNombre d'illustrations : "
                  f"{prompts.illustration_count(state['hero'], state['request'].feedback)}."
                + prompts.remarks_block(state["remarks"].get("planner", []))
                + "\n\nÉcris le plan du chapitre.")
        plan, cost = models.ask("planner", prompts.PLANNER_SYSTEM, user, ScenePlan, config)
        return {"plan": plan, "costs": [cost]}

    def writer(state: State, config: RunnableConfig) -> dict:
        hero, request = state["hero"], state["request"]
        user = (prompts.context_block(hero, state["bible"], request)
                + f"\n\n<plan>\n{state['plan'].model_dump_json(indent=2)}\n</plan>"
                + "\n\n<cibles_de_niveau>\n" + prompts.describe_target(hero, request.feedback)
                + "\n</cibles_de_niveau>"
                + prompts.remarks_block(state["remarks"].get("writer", []))
                + "\n\nÉcris le chapitre.")
        draft, cost = models.ask("writer", prompts.WRITER_SYSTEM, user, Draft, config)
        return {"draft": draft, "costs": [cost]}

    def adapter(state: State, config: RunnableConfig) -> dict:
        hero, request = state["hero"], state["request"]
        before = to_chapter(request, state["plan"], state["draft"], hero.grade, state["iteration"])
        feedback = prompts.FEEDBACK_LABEL.get(request.feedback, "aucun") if request.feedback else "aucun"
        user = (f"<enfant>\nPrénom : {hero.first_name}, {hero.age} ans, {hero.grade}.\n"
                f"Niveau de lecture : {hero.reading_level}\nDernier avis : {feedback}\n</enfant>\n\n"
                f"<cibles_de_niveau>\n{prompts.describe_target(hero, request.feedback)}\n"
                f"</cibles_de_niveau>\n\n"
                f"<mesures_actuelles>\n{before.metrics.model_dump_json(indent=2)}\n</mesures_actuelles>\n\n"
                f"<chapitre>\n{json.dumps(state['draft'].model_dump(), ensure_ascii=False, indent=2)}\n"
                f"</chapitre>"
                + prompts.remarks_block(state["remarks"].get("adapter", []))
                + "\n\nRends le chapitre ajusté.")
        adapted, cost = models.ask("adapter", prompts.ADAPTER_SYSTEM, user, Draft, config)
        chapter = to_chapter(request, state["plan"], adapted, hero.grade, state["iteration"])
        return {"draft": adapted, "chapter": chapter, "costs": [cost]}

    def reviewer(state: State, config: RunnableConfig) -> dict:
        chapter = state["chapter"]
        problems = check(chapter, state["hero"], state["bible"])
        user = reviewer_prompt(state["hero"], state["bible"], state["request"], chapter, problems)
        raw, cost = models.ask("reviewer", prompts.REVIEWER_SYSTEM, user, RawReview, config)
        review = build_review(raw, cost.model, problems)
        chapter = chapter.model_copy(update={"review": review})
        best = state.get("best")
        if best is None or review.weighted_average > best.review.weighted_average:
            best = chapter
        remarks: dict[str, list[str]] = {}
        for s in review.scores:
            for agent in s.target_agents:
                remarks.setdefault(agent, []).append(f"{s.criterion} ({s.score}/5) : {s.remark}")
        restart = next((a for a in AGENT_ORDER if a in remarks), "writer")
        return {"chapter": chapter, "review": review, "best": best, "remarks": remarks,
                "restart_from": restart, "costs": [cost]}

    def after_review(state: State) -> str:
        reviewed = state["iteration"] - state.get("round_start", 1) + 1
        if state["review"].passed or reviewed >= max_iterations:
            return "human"
        return "next_round"

    def next_round(state: State) -> Command:
        return Command(update={"iteration": state["iteration"] + 1}, goto=state["restart_from"])

    def human(state: State) -> Command:
        chapter = state["chapter"] if state["review"].passed else state["best"]
        decision = interrupt({
            "title": chapter.title,
            "iteration": chapter.iteration,
            "latest_iteration": state["iteration"],
            "review": chapter.review.model_dump(),
            "text": chapter_text(chapter),
        })
        action = decision.get("action") if isinstance(decision, dict) else decision
        if action == "approve":
            return Command(update={"chapter": chapter, "status": "approved"}, goto="save")
        if action == "revise":
            comment = decision.get("comment", "") if isinstance(decision, dict) else ""
            # A new round: the versions the parent has seen no longer count as "best".
            return Command(update={"remarks": {"writer": [f"Demande du parent : {comment}"]},
                                   "iteration": state["iteration"] + 1,
                                   "round_start": state["iteration"] + 1, "best": None,
                                   "human_rounds": state["human_rounds"] + 1},
                           goto="writer")
        return Command(update={"status": "rejected"}, goto="save")

    def save(state: State) -> dict:
        out = Path(state.get("output_dir") or Path(state["story_dir"]) / "chapters"
                   / f"{state['chapter_number']:02d}")
        out.mkdir(parents=True, exist_ok=True)
        chapter = state["chapter"].model_copy(update={"costs": state["costs"]})
        name = "chapter.json" if state["status"] == "approved" else "chapter.rejected.json"
        (out / name).write_text(chapter.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return {}

    g = StateGraph(State)
    g.add_node("load", load)
    g.add_node("planner", planner)
    g.add_node("writer", writer)
    g.add_node("adapter", adapter)
    g.add_node("reviewer", reviewer)
    g.add_node("next_round", next_round, destinations=AGENT_ORDER)
    g.add_node("human", human, destinations=("save", "writer"))
    g.add_node("save", save)
    g.add_edge(START, "load")
    g.add_edge("load", "planner")
    g.add_edge("planner", "writer")
    g.add_edge("writer", "adapter")
    g.add_edge("adapter", "reviewer")
    g.add_conditional_edges("reviewer", after_review, ["human", "next_round"])
    g.add_edge("save", END)
    return g.compile(checkpointer=checkpointer)


__all__ = ["State", "build_graph", "to_chapter", "chapter_text", "build_review", "DraftBlock"]
