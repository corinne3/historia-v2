"""Evaluation: run every request of eval/requests.jsonl with one profile, then compare.

    historia-eval run --profile local            # resumable: done cases are skipped
    historia-eval run --profile api --limit 5
    historia-eval judge --model openai:gpt-5.5   # re-score every chapter with one judge
    historia-eval report                         # markdown table, every profile found

One JSON file per case in runs/eval/<profile>/<case>.json. The graph stops at the human
review step: the evaluation reads the chapter there and does not approve it.
When Langfuse is on, each case is one session, with its scores attached.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import traceback
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from historia import tracing
from historia.checks import check
from historia.graph import build_graph, build_review, reviewer_prompt, serializer
from historia.llm import ROOT, ModelSet
from historia.prompts import REVIEWER_SYSTEM, RawReview, level_target
from historia.schemas import Chapter, ChapterRequest, HeroSheet, StoryBible

REQUESTS = ROOT / "eval" / "requests.jsonl"
OUT = ROOT / "runs" / "eval"


def load_cases(path: Path = REQUESTS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def level_checks(chapter: Chapter, hero: HeroSheet) -> dict:
    """Did the chapter hit the length and sentence targets of its grade?"""
    target = level_target(hero, chapter.request.feedback)
    low, high = target["words"]
    m = chapter.metrics
    return {
        "words_in_range": low <= m.words <= high,
        "sentences_short_enough": m.words_per_sentence <= max(target["sentence"], 10),
        "child_share_in_range": target["child_share"][0] <= m.child_word_ratio <= target["child_share"][1],
    }


def run_case(case: dict, models: ModelSet, max_iterations: int) -> dict:
    story_dir = ROOT / "data" / "stories" / case["story"]
    request = ChapterRequest.model_validate(case["request"])
    hero = HeroSheet.model_validate_json((story_dir / "hero.json").read_text(encoding="utf-8"))
    session = f"eval-{models.profile}-{case['id']}"
    handlers = tracing.callbacks()
    config = {"configurable": {"thread_id": session}, "callbacks": handlers,
              "metadata": {"langfuse_session_id": session, "langfuse_tags": ["eval", models.profile],
                           "case": case["id"]},
              "run_name": f"eval:{models.profile}:{case['id']}"}
    models.format_errors.clear()
    graph = build_graph(models, max_iterations, InMemorySaver(serde=serializer()))
    start = time.monotonic()
    record: dict = {"case": case["id"], "profile": models.profile, "models": models.models}
    try:
        result = graph.invoke({"story_dir": str(story_dir), "chapter_number": request.chapter_number,
                               "request": request}, config)
    except Exception as error:  # the chapter failed: that is a result too
        record.update(ok=False, error=f"{type(error).__name__}: {error}"[:500],
                      trace=traceback.format_exc()[-2000:], seconds=round(time.monotonic() - start, 1),
                      format_errors=dict(models.format_errors))
        return record
    state = graph.get_state(config).values
    chapter: Chapter = state["chapter"] if state["review"].passed else state["best"]
    costs = state["costs"]
    first_review = next((c for c in costs if c.agent == "reviewer"), None)
    record.update(
        ok=True,
        seconds=round(time.monotonic() - start, 1),
        iterations=state["iteration"],
        passed=chapter.review.passed,
        passed_first=state["iteration"] == 1 and chapter.review.passed,
        score=chapter.review.weighted_average,
        scores={s.criterion: s.score for s in chapter.review.scores},
        metrics=chapter.metrics.model_dump(),
        level=level_checks(chapter, hero),
        code_problems=[p.message for p in check(chapter, hero, StoryBible.model_validate(state["bible"].model_dump()))],
        cost_eur=round(sum(c.cost_eur for c in costs), 4),
        calls=len(costs),
        fallbacks=sum(c.fallback_used for c in costs),
        format_errors=dict(models.format_errors),
        tokens_out=sum(c.output_tokens for c in costs),
        reviewer_model=first_review.model if first_review else None,
        chapter=chapter.model_dump(mode="json"),
    )
    if tracing.enabled():
        from langfuse import get_client

        lf = get_client()
        for name, value in [("passed", float(record["passed"])), ("review_score", record["score"]),
                            ("iterations", float(record["iterations"])),
                            ("words_in_range", float(record["level"]["words_in_range"]))]:
            lf.create_score(name=name, value=value, session_id=session)
    return record


def run(profile: str, limit: int | None, max_iterations: int, only: list[str] | None) -> None:
    models = ModelSet(profile)
    out = OUT / profile
    out.mkdir(parents=True, exist_ok=True)
    cases = [c for c in load_cases() if not only or c["id"] in only][:limit]
    for i, case in enumerate(cases, 1):
        target = out / f"{case['id']}.json"
        if target.exists():
            continue
        print(f"[{i}/{len(cases)}] {case['id']} ...", end=" ", flush=True)
        record = run_case(case, models, max_iterations)
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{'ok' if record['ok'] else 'ERROR'} {record['seconds']} s"
              + (f", score {record['score']}, {'passed' if record['passed'] else 'failed'}" if record["ok"] else ""))
        tracing.flush()


def judge(model_id: str) -> None:
    """Same judge for every chapter, so review scores can be compared across profiles."""
    models = ModelSet("judge", {"reviewer": [model_id]})
    key = model_id.replace(":", "_").replace("/", "_")
    for path in sorted(OUT.glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not record["ok"] or key in record.get("judges", {}):
            continue
        chapter = Chapter.model_validate(record["chapter"])
        story_dir = ROOT / "data" / "stories" / chapter.story_id
        hero = HeroSheet.model_validate_json((story_dir / "hero.json").read_text(encoding="utf-8"))
        bible_path = story_dir / "bible.json"
        bible = (StoryBible.model_validate_json(bible_path.read_text(encoding="utf-8"))
                 if bible_path.exists() else StoryBible(story_id=hero.story_id))
        try:
            problems = check(chapter, hero, bible)
            raw, cost = models.ask("reviewer", REVIEWER_SYSTEM,
                                   reviewer_prompt(hero, bible, chapter.request, chapter, problems), RawReview)
        except Exception as error:
            print(f"{path.parent.name}/{path.stem}: judge failed ({type(error).__name__})")
            continue
        review = build_review(raw, cost.model, problems)
        record.setdefault("judges", {})[key] = {
            "score": review.weighted_average, "passed": review.passed,
            "scores": {s.criterion: s.score for s in review.scores}, "cost_eur": cost.cost_eur}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{path.parent.name}/{path.stem}: {review.weighted_average}")


def _mean(values: list[float]) -> str:
    return f"{statistics.mean(values):.2f}" if values else "–"


def _pct(values: list[bool]) -> str:
    return f"{100 * sum(values) / len(values):.0f} %" if values else "–"


def report() -> str:
    rows = []
    for folder in sorted(p for p in OUT.glob("*") if p.is_dir()):
        records = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("*.json"))]
        if not records:
            continue
        ok = [r for r in records if r["ok"]]
        rows.append([
            folder.name,
            str(len(records)),
            _pct([not r["ok"] for r in records]),
            _pct([r["passed_first"] for r in ok]),
            _pct([r["passed"] for r in ok]),
            _mean([r["iterations"] for r in ok]),
            _mean([r["score"] for r in ok]),
            _pct([r["level"]["words_in_range"] for r in ok]),
            _pct([r["level"]["sentences_short_enough"] for r in ok]),
            _mean([r["metrics"]["rare_word_ratio"] for r in ok if r["metrics"]["rare_word_ratio"] is not None]),
            str(sum(sum(r.get("format_errors", {}).values()) for r in records)),
            str(sum(r.get("fallbacks", 0) for r in ok)),
            _mean([r["seconds"] / 60 for r in ok]),
            _mean([r["cost_eur"] for r in ok]),
            " ".join(f"{k}: {_mean([r['judges'][k]['score'] for r in ok if k in r.get('judges', {})])}"
                     for k in sorted({k for r in ok for k in r.get("judges", {})})) or "–",
        ])
    head = ["Profile", "Cases", "Crashed", "Passed 1st try", "Passed", "Rounds", "Review /5",
            "Length OK", "Sentences OK", "Rare words", "Bad JSON", "Fallbacks", "Min/chapter", "EUR/chapter", "Same judge /5"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    note = ("\n\nReview scores come from each profile's own reviewer: compare them across profiles "
            "only after `historia-eval judge`, which re-scores every chapter with the same judge.")
    return "\n".join(lines) + note


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="historia-eval")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--profile", default="local")
    r.add_argument("--limit", type=int)
    r.add_argument("--max-iterations", type=int, default=3)
    r.add_argument("--only", nargs="*", help="case ids, e.g. leo-01 nina-02")
    j = sub.add_parser("judge")
    j.add_argument("--model", default="openai:gpt-5.5")
    sub.add_parser("report")
    args = parser.parse_args(argv)
    if args.cmd == "run":
        run(args.profile, args.limit, args.max_iterations, args.only)
    elif args.cmd == "judge":
        judge(args.model)
        tracing.flush()
    else:
        print(report())


if __name__ == "__main__":
    main()
