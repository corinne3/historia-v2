"""Command line.

    historia run data/stories/leo 4 --profile local
    historia resume <thread_id> approve | revise "plus de suspense" | reject
    historia resume <thread_id> retry      # after a crash: rerun from the step that failed

`run` stops at the human review step and prints the chapter. Answer at once, or come back
later with `resume`: the state is kept in runs/checkpoints.sqlite.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import contextmanager
import sys
import uuid
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from historia import tracing
from historia.progress import Progress
from historia.graph import build_graph, serializer
from historia.llm import ROOT, ModelSet

RUNS = ROOT / "runs"


@contextmanager
def _checkpointer():
    RUNS.mkdir(exist_ok=True)
    conn = sqlite3.connect(RUNS / "checkpoints.sqlite", check_same_thread=False)
    try:
        yield SqliteSaver(conn, serde=serializer())
    finally:
        conn.close()


def _config(thread_id: str, profile: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "callbacks": [Progress(), *tracing.callbacks()],
            "metadata": {"langfuse_session_id": thread_id, "profile": profile},
            "run_name": f"chapter:{profile}"}


def _show(result: dict, thread_id: str) -> None:
    pending = result.get("__interrupt__")
    if pending:
        payload = pending[0].value
        review = payload["review"]
        print(payload["text"])
        shown, latest = payload["iteration"], payload.get("latest_iteration", payload["iteration"])
        print(f"\nRelecteur : {review['weighted_average']}/5, "
              f"{'validé' if review['passed'] else 'pas validé'} (version {shown}"
              + (f", la meilleure des versions relues ; la dernière est la {latest})" if shown != latest else ")"))
        for s in review["scores"]:
            print(f"  {s['criterion']:<17} {s['score']}/5  {s['remark']}")
        print(f"\nÀ toi : historia resume {thread_id} approve | revise \"...\" | reject")
        return
    costs = result.get("costs", [])
    total = sum(c.cost_eur for c in costs)
    seconds = sum(c.duration_s for c in costs)
    print(f"Terminé : {result.get('status')}. {len(costs)} appels, {total:.3f} EUR, {seconds:.0f} s.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="historia")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="write a chapter")
    run.add_argument("story_dir", type=Path)
    run.add_argument("chapter", type=int)
    run.add_argument("--profile", default="local")
    run.add_argument("--max-iterations", type=int, default=3)
    resume = sub.add_parser("resume", help="answer the human review step")
    resume.add_argument("thread_id")
    resume.add_argument("action", choices=["approve", "revise", "reject", "retry"])
    resume.add_argument("comment", nargs="?", default="")
    args = parser.parse_args(argv)

    with _checkpointer() as saver:
        if args.cmd == "run":
            thread_id = f"{args.story_dir.name}-{args.chapter}-{args.profile}-{uuid.uuid4().hex[:6]}"
            (RUNS / "threads").mkdir(parents=True, exist_ok=True)
            (RUNS / "threads" / f"{thread_id}.json").write_text(
                json.dumps({"profile": args.profile, "max_iterations": args.max_iterations}))
            graph = build_graph(ModelSet(args.profile), args.max_iterations, saver)
            print(f"Run {thread_id}. Langfuse : {'activé' if tracing.enabled() else 'désactivé'}.", flush=True)
            result = graph.invoke({"story_dir": str(args.story_dir), "chapter_number": args.chapter},
                                  _config(thread_id, args.profile))
        else:
            thread_id = args.thread_id
            meta_file = RUNS / "threads" / f"{thread_id}.json"
            if not meta_file.exists():
                sys.exit(f"Run inconnu : {thread_id}")
            meta = json.loads(meta_file.read_text())
            graph = build_graph(ModelSet(meta["profile"]), meta["max_iterations"], saver)
            command = None if args.action == "retry" else Command(
                resume={"action": args.action, "comment": args.comment})
            result = graph.invoke(command, _config(thread_id, meta["profile"]))
        _show(result, thread_id)
    tracing.flush()


if __name__ == "__main__":
    main()
