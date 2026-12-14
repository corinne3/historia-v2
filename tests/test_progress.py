from langgraph.checkpoint.memory import InMemorySaver

from historia.graph import build_graph
from historia.llm import ModelSet
from historia.progress import Progress
from tests.fakes import FakeModel
from tests.test_graph import ROLES, STORY


def test_progress_prints_each_step(tmp_path, capsys):
    fake = FakeModel([5], fail_first=1)
    graph = build_graph(ModelSet("t", ROLES, {"fake:a": fake.runnable()}), checkpointer=InMemorySaver())
    graph.invoke({"story_dir": str(STORY), "chapter_number": 4, "output_dir": str(tmp_path)},
                 {"configurable": {"thread_id": "p"}, "callbacks": [Progress()]})
    out = capsys.readouterr().out
    assert "mal formée" in out
