from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import sqlite3

from historia.graph import build_graph, serializer
from historia.llm import ModelSet
from historia.schemas import Chapter
from tests.fakes import FakeModel

STORY = Path(__file__).resolve().parents[1] / "data" / "stories" / "leo"
ROLES = {r: ["fake:a"] for r in ("planner", "writer", "adapter", "reviewer")}


def run(fake: FakeModel, tmp_path: Path, models=None, chats=None):
    models = models or ROLES
    graph = build_graph(ModelSet("test", models, chats or {"fake:a": fake.runnable()}),
                        max_iterations=3, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t1"}}
    result = graph.invoke({"story_dir": str(STORY), "chapter_number": 4, "output_dir": str(tmp_path)}, config)
    return graph, config, result


def test_good_chapter_goes_straight_to_human_review(tmp_path):
    fake = FakeModel([5])
    graph, config, result = run(fake, tmp_path)
    assert fake.calls == ["planner", "writer", "adapter", "reviewer"]
    assert result["__interrupt__"][0].value["review"]["passed"]
    result = graph.invoke(Command(resume={"action": "approve"}), config)
    assert result["status"] == "approved"
    saved = Chapter.model_validate_json((tmp_path / "chapter.json").read_text(encoding="utf-8"))
    assert saved.title == "La trappe (adaptée)"
    assert saved.metrics.words > 0
    assert len(saved.costs) == 4


def test_weak_chapter_is_corrected_twice_at_most(tmp_path):
    fake = FakeModel([2, 2, 2])
    _, _, result = run(fake, tmp_path)
    assert fake.calls.count("reviewer") == 3  # 1 version + 2 corrections
    assert fake.calls.count("planner") == 1  # the reviewer targeted the writer only
    assert not result["__interrupt__"][0].value["review"]["passed"]


def test_parent_asks_for_a_change(tmp_path):
    fake = FakeModel([5, 5])
    graph, config, _ = run(fake, tmp_path)
    result = graph.invoke(Command(resume={"action": "revise", "comment": "plus drôle"}), config)
    assert "__interrupt__" in result
    assert fake.calls[-3:] == ["writer", "adapter", "reviewer"]
    graph.invoke(Command(resume={"action": "reject"}), config)
    assert (tmp_path / "chapter.rejected.json").exists()


def test_fallback_model_takes_over(tmp_path):
    broken = FakeModel([5], fail_first=100)
    good = FakeModel([5])
    models = {r: ["fake:broken", "fake:good"] for r in ROLES}
    _, _, result = run(good, tmp_path, models,
                       {"fake:broken": broken.runnable(), "fake:good": good.runnable()})
    assert all(c.fallback_used for c in result["costs"])
    assert good.calls == ["planner", "writer", "adapter", "reviewer"]


def test_resume_later_from_sqlite(tmp_path, caplog):
    """The human review can come back hours later: state survives in SQLite."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    db = tmp_path / "cp.sqlite"
    config = {"configurable": {"thread_id": "t2"}}
    fake = FakeModel([5])
    graph = build_graph(ModelSet("test", ROLES, {"fake:a": fake.runnable()}),
                        checkpointer=SqliteSaver(sqlite3.connect(db, check_same_thread=False), serde=serializer()))
    graph.invoke({"story_dir": str(STORY), "chapter_number": 4, "output_dir": str(tmp_path)}, config)
    graph = build_graph(ModelSet("test", ROLES, {"fake:a": FakeModel([]).runnable()}),
                        checkpointer=SqliteSaver(sqlite3.connect(db, check_same_thread=False), serde=serializer()))
    result = graph.invoke(Command(resume={"action": "approve"}), config)
    assert "unregistered type" not in caplog.text  # our types are allowed explicitly
    assert result["status"] == "approved"
    assert (tmp_path / "chapter.json").exists()


def test_reviewer_can_send_back_to_the_planner(tmp_path):
    fake = FakeModel([2, 5], target="planner")
    _, _, result = run(fake, tmp_path)
    assert fake.calls == ["planner", "writer", "adapter", "reviewer"] * 2
    assert result["__interrupt__"][0].value["review"]["passed"]


def test_retry_after_a_crash_reruns_only_the_failed_step(tmp_path):
    fake = FakeModel([5], crash_reviewer=2)  # the try and the retry both fail
    graph = build_graph(ModelSet("test", ROLES, {"fake:a": fake.runnable()}), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "crash"}}
    try:
        graph.invoke({"story_dir": str(STORY), "chapter_number": 4, "output_dir": str(tmp_path)}, config)
        raise AssertionError("should have crashed")
    except ConnectionError:
        pass
    result = graph.invoke(None, config)  # what `historia resume <id> retry` does
    assert fake.calls == ["planner", "writer", "adapter", "reviewer"]
    assert "__interrupt__" in result


def test_parent_revision_starts_a_new_round(tmp_path):
    """14 Dec bug: after a parent's revise, the old version (5/5 before code checks) came back as 'best'."""
    fake = FakeModel([5, 2, 2, 2])
    graph, config, _ = run(fake, tmp_path)
    result = graph.invoke(Command(resume={"action": "revise", "comment": "moins de répétitions"}), config)
    payload = result["__interrupt__"][0].value
    assert fake.calls.count("reviewer") == 4  # 1 + a new round of 3 versions
    assert payload["iteration"] >= 2  # never the version the parent sent back
    assert payload["latest_iteration"] == 4


def test_review_only_model_is_unloaded_after_each_call():
    models = ModelSet("local")
    assert models.chat("ollama:llama3.2:3b").keep_alive == "0s"
    assert models.chat("ollama:qwen3:4b").keep_alive != "0s"
